#include "cuda_backend.h"
#include "phase_profiler.h"
#include "split.cuh"
#include "fused.cuh"
#include "fixed_stage.cuh"
#include "fixed_global.cuh"
#include "../common/rk_updates.cuh"
#include "../common/weno_cfl.cuh"
#include "../common/cfl_diagnostics.cuh"
#include "../common/cfl_reduction.cuh"
#include "../common/weno_options.cuh"
#include "launch.cuh"
#include "opt_config.cuh"
#include <memory>
#include <algorithm>
#include <stdexcept>
#include <climits>

namespace {

template<typename Kernel>
Kernel select_weno3_kernel(WenoTile mode, Kernel direct, Kernel state, Kernel faces) {
    if (mode == WenoTile::state) return state;
    if (mode == WenoTile::faces) return faces;
    return direct;
}

template<RkStage stage>
auto select_weno3_stage(WenoTile mode) {
    return select_weno3_kernel(mode, weno3::fp_cuda_weno_fused_stage_2d_kernel<stage>,
                               fp_cuda_weno3_tiled_stage_kernel<stage, false>,
                               fp_cuda_weno3_tiled_stage_kernel<stage, true>);
}

A11Options a11_options() {
    const auto flag = [](const char* name) {
        const char* p = std::getenv(name);
        if (!p || std::string(p) == "0") return false;
        if (std::string(p) == "1") return true;
        throw std::runtime_error(std::string(name) + " expects 0 or 1");
    };
    A11Options a;
    a.warp = flag("FP_WENO3_A11_WARP_FACES");
    a.lb4 = flag("FP_WENO3_A11_LB4");
    a.reload = flag("FP_WENO3_A11_SCOPED_RELOAD");
    a.zero_tau = flag("FP_WENO3_A11_ZERO_TAU");
    if (const char* p = std::getenv("FP_WENO3_A11_LOCAL")) {
        if (*p < '0' || *p > '7' || p[1] != '\0')
            throw std::runtime_error("FP_WENO3_A11_LOCAL expects 0..7");
        a.local = *p - '0';
        if (a.local && (!a.zero_tau || ((a.local <= 4 || a.local == 7) && !a.lb4)))
            throw std::runtime_error("A11 LOCAL requires ZERO_TAU=1 and modes 1..4,7 require LB4=1");
    }
    if (a.zero_tau && (a.warp || a.reload))
        throw std::runtime_error("A11 ZERO_TAU supports only baseline or LB4 scheduling");
    if (const char* p = std::getenv("FP_WENO3_A11_STAGE")) {
        if (*p < '0' || *p > '2' || p[1] != '\0')
            throw std::runtime_error("FP_WENO3_A11_STAGE expects 0..2");
        a.stage = *p - '0';
        if (a.stage && !(a.local == 6 || a.local == 7))
            throw std::runtime_error("A11 STAGE requires LOCAL=6 or LOCAL=7");
    }
    if (const char* p = std::getenv("FP_WENO3_A11_IO")) {
        if (*p < '0' || *p > '3' || p[1] != '\0')
            throw std::runtime_error("FP_WENO3_A11_IO expects 0..3");
        a.io = *p - '0';
        if (a.io && a.local != 6 && a.local != 7)
            throw std::runtime_error("A11 IO requires LOCAL=6 or LOCAL=7");
    }
    if (a.warp + a.lb4 + a.reload > 1)
        throw std::runtime_error("Select one A11 kernel experiment at a time");
    if (const char* p = std::getenv("FP_WENO3_A11_CARVEOUT")) {
        const std::string value(p);
        if (value=="60" || value=="80" || value=="100" || value=="-1")
            a.carveout = std::stoi(value);
        else throw std::runtime_error("FP_WENO3_A11_CARVEOUT expects -1, 60, 80 or 100");
    }
    return a;
}

template<class Kernel>
void check_shape(Kernel kernel, const FixedShape& shape, dim3 grid, bool print, int carveout) {
    int device, active;
    cudaDeviceProp prop{};
    cudaFuncAttributes attr{};
    check_cuda(cudaGetDevice(&device),"shape device");
    check_cuda(cudaGetDeviceProperties(&prop,device),"shape limits");
    check_cuda(cudaFuncGetAttributes(&attr,kernel),"shape kernel resources");
    const int threads = shape.bx * shape.by;
    const size_t capacity = std::max(prop.sharedMemPerBlock,prop.sharedMemPerBlockOptin);
    if (shape.bx>prop.maxThreadsDim[0] || shape.by>prop.maxThreadsDim[1] ||
        threads>prop.maxThreadsPerBlock || threads>attr.maxThreadsPerBlock ||
        grid.x>unsigned(prop.maxGridSize[0]) || grid.y>unsigned(prop.maxGridSize[1]) ||
        attr.sharedSizeBytes+shape.dynamic>capacity || attr.numRegs*threads>prop.regsPerBlock)
        throw std::runtime_error("Fixed WENO block exceeds device resources");
    if (shape.dynamic)
        check_cuda(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(shape.dynamic)),"shape shared memory opt-in");
    if (carveout >= 0)
        check_cuda(cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,
                                        carveout),"A11 preferred shared memory carveout");
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,threads,shape.dynamic),
               "shape occupancy");
    if (!active) throw std::runtime_error("Fixed WENO shape has no resident blocks");
    if (print) std::cerr << "WENO_RESOURCES regs=" << attr.numRegs << " static=" << attr.sharedSizeBytes
                         << " dynamic=" << shape.dynamic << " active=" << active << '\n';
}

}  // namespace

namespace fp {

SimulationResult2D cuda_run_weno3_2d(const RuntimeConfig& config,
                                     const Grid2D& grid,
                                     const Field2D& initial_state) {
    if (initial_state.nx != grid.nx || initial_state.ny != grid.ny) {
        throw std::runtime_error("2D initial state size does not match grid.");
    }

    const bool fuse_rk = use_weno_rk_fusion();
    const opt::OptimizationConfig options(fuse_rk);
    // An explicit fixed-tile selection must never silently enter the generic solver.
    const char* setting = std::getenv("FP_WENO3_FAST_ARITH");
    const char* layout_setting = std::getenv("FP_WENO3_FIXED_LAYOUT");
    const char* global_setting = std::getenv("FP_WENO3_FIXED_GLOBAL");
    const char* block_setting = std::getenv("FP_WENO3_FIXED_BLOCK");
    const char* outputs_setting = std::getenv("FP_WENO3_FIXED_OUTPUTS");
    const char* state_pad = std::getenv("FP_WENO3_FIXED_STATE_PAD");
    const char* flux_pad = std::getenv("FP_WENO3_FIXED_FLUX_PAD");
    const A11Options a11 = a11_options();
    if (a11.active() && !(state_pad && flux_pad))
        throw std::runtime_error("A11 options require explicit fixed padding");
    if (state_pad || flux_pad) {
#if !defined(FP_FIXED_SET_padding)
        throw std::runtime_error("Fixed padding requires FP_FIXED_SET=padding");
#endif
        const auto valid = [](const char* p) {
            return p && (*p=='0' || *p=='1' || *p=='2' || *p=='4') && p[1]=='\0';
        };
        if (!block_setting || !valid(state_pad) || !valid(flux_pad))
            throw std::runtime_error("Set both fixed paddings to 0, 1, 2 or 4 with the A10 block");
    }
    FixedShape shape;
    if (block_setting || outputs_setting) {
#if !defined(FP_FIXED_SET_shape) && !defined(FP_FIXED_SET_padding)
        throw std::runtime_error("FP_WENO3_FIXED_BLOCK requires FP_FIXED_SET=shape or padding");
#endif
        if (!global_setting || !block_setting || !outputs_setting)
            throw std::runtime_error("Set FP_WENO3_FIXED_GLOBAL, FP_WENO3_FIXED_BLOCK and FP_WENO3_FIXED_OUTPUTS together");
    }
    if (global_setting && !setting)
        throw std::runtime_error("FP_WENO3_FIXED_GLOBAL requires FP_WENO3_FAST_ARITH");
    const FixedGlobal global = select_global(global_setting);
    if (layout_setting && !setting)
        throw std::runtime_error("FP_WENO3_FIXED_LAYOUT requires FP_WENO3_FAST_ARITH");
    if (options.active) {
        if (setting) throw std::runtime_error("FP_WENO3_FAST_ARITH conflicts with the generic FP_OPT path");
        return opt::solve(config, grid, initial_state, options);
    }
    PhaseProfile profile;
    profile.enabled = PhaseProfile::requested();
    const WenoLaunch mode = options.graph == 1 ? WenoLaunch::graph : weno3_launch_mode();
    const WenoTile tile = weno3_tile_mode();
    if (global_setting && mode != WenoLaunch::stream)
        throw std::runtime_error("FP_WENO3_FIXED_GLOBAL requires stream launch");
    auto rhs_kernel = select_weno3_kernel(tile, fp_cuda_weno3_rhs_2d_kernel,
                            fp_cuda_weno3_tiled_rhs_kernel<false>, fp_cuda_weno3_tiled_rhs_kernel<true>);
    if (setting) {
        if (tile != WenoTile::faces || fuse_rk)
            throw std::runtime_error("FP_WENO3_FAST_ARITH requires faces and split RK");
        std::string variant(setting);
        if (variant == "base") variant = "mask0";
        if (variant == "weno") variant = "mask2";
        if (variant == "rho") variant = "mask8";
        if (variant == "both") variant = "mask10";
        // Only the host selects a specialization. The shared arrays stay static.
        if (layout_setting && (layout_setting[0] < '0' || layout_setting[0] > '3' || layout_setting[1]))
            throw std::runtime_error("FP_WENO3_FIXED_LAYOUT expects 0, 1, 2 or 3");
        const int layout = layout_setting ? layout_setting[0] - '0' : 0;
        // Keep unrelated instantiations out of the timed CUDA module.
#define FIXED_AOS(M) if (variant == "mask" #M && layout == 0 && global.id == 0) rhs_kernel = fp_cuda_weno3_tiled_rhs_kernel<true, M, 0>; else
#define FIXED_TABLES(M) if (variant == "mask" #M) rhs_kernel = fixed_layout_rhs<M>(layout); else
#if defined(FP_FIXED_SET_padding)
#define FIXED_PADDING(M,L,G,X,Y) if (variant=="mask" #M && layout==L && global.id==G && state_pad && \
        std::string(block_setting)==#X "x" #Y && std::string(outputs_setting)=="1") \
        rhs_kernel = fixed_pad_rhs<M,L,G,X,Y>(*state_pad-'0',*flux_pad-'0',shape,a11); else
        FIXED_PADDING(54,0,2,16,16) FIXED_PADDING(26,3,2,8,32) FIXED_PADDING(58,0,1,8,32)
        if (!block_setting && variant=="mask0" && layout==0 && global.id==0)
            rhs_kernel = fp_cuda_weno3_tiled_rhs_kernel<true>; else
#undef FIXED_PADDING
#elif defined(FP_FIXED_SET_shape)
#define FIXED_SHAPE(M,L,G) if (variant == "mask" #M && layout == L && global.id == G && block_setting) \
        rhs_kernel = fixed_shape_rhs<M,L,G>(block_setting,outputs_setting,shape); else
        FIXED_SHAPE(54,0,2) FIXED_SHAPE(26,3,2) FIXED_SHAPE(58,0,1)
        if (!block_setting && variant=="mask0" && layout==0 && global.id==0)
            rhs_kernel = fp_cuda_weno3_tiled_rhs_kernel<true>; else
#undef FIXED_SHAPE
#elif defined(FP_FIXED_SET_global)
#define FIXED_GLOBAL(M,L) if (variant == "mask" #M && layout == L) rhs_kernel = fixed_global_rhs<M,L>(global.id); else
        FIXED_AOS(0) FIXED_AOS(2) FIXED_AOS(8) FIXED_AOS(10)
        FIXED_GLOBAL(54,0) FIXED_GLOBAL(26,3) FIXED_GLOBAL(58,0)
#undef FIXED_GLOBAL
#elif defined(FP_FIXED_SET_layout)
        FIXED_AOS(0) FIXED_AOS(2) FIXED_AOS(8) FIXED_AOS(10)
        FIXED_TABLES(22) FIXED_TABLES(26) FIXED_TABLES(54) FIXED_TABLES(58)
#else
#if defined(FP_FIXED_SET_all)
#define FIXED_RHS(M) FIXED_TABLES(M)
#else
#define FIXED_RHS(M) FIXED_AOS(M)
#endif
        FIXED_RHS(0) FIXED_RHS(1) FIXED_RHS(2) FIXED_RHS(3) FIXED_RHS(8)
        FIXED_RHS(6) FIXED_RHS(10) FIXED_RHS(14) FIXED_RHS(18) FIXED_RHS(22) FIXED_RHS(26) FIXED_RHS(30)
        FIXED_RHS(34) FIXED_RHS(38) FIXED_RHS(42) FIXED_RHS(46)
        FIXED_RHS(50) FIXED_RHS(54) FIXED_RHS(58) FIXED_RHS(62)
#undef FIXED_RHS
#endif
        throw std::runtime_error("FP_WENO3_FAST_ARITH: unsupported variant for this FP_FIXED_SET");
#undef FIXED_TABLES
#undef FIXED_AOS
        if (std::getenv("FP_OPT_PRINT") && std::string(std::getenv("FP_OPT_PRINT")) == "1") {
            std::cerr << "WENO_FIXED " << variant << " faces=1 split=" << !a11.stage << '\n';
            if (a11.stage) std::cerr << "WENO_STAGE " << a11.stage << '\n';
            if (a11.io) std::cerr << "WENO_IO " << a11.io << '\n';
            std::cerr << "WENO_LAYOUT " << layout << '\n';
            if (global_setting) std::cerr << "WENO_GLOBAL " << global_setting << '\n';
            if (block_setting) std::cerr << "WENO_SHAPE " << block_setting << " k=" << shape.outputs << '\n';
            if (state_pad) std::cerr << "WENO_PAD state=" << state_pad << " flux=" << flux_pad << '\n';
            if (state_pad) std::cerr << "WENO_A11 warp=" << a11.warp << " lb4=" << a11.lb4
                                     << " reload=" << a11.reload << " carveout=" << a11.carveout << '\n';
            if (a11.zero_tau) std::cerr << "WENO_ZERO_TAU 1\n";
            if (a11.local) std::cerr << "WENO_LOCAL " << a11.local << '\n';
        }
    }
    const FixedStage fixed_stage = select_fixed_stage(a11,rhs_kernel);
    const bool paired_words = (a11.io & 1) != 0;
    const bool defer_wait = (a11.io & 2) != 0;
    if (a11.io && (mode != WenoLaunch::stream || !global.id))
        throw std::runtime_error("A11 IO requires a fixed global layout and stream launch");
    const auto stage1_kernel = select_weno3_stage<RkStage::euler>(tile);
    const auto stage2_kernel = select_weno3_stage<RkStage::rk3_middle>(tile);
    const auto stage3_kernel = select_weno3_stage<RkStage::rk3_final>(tile);
    const bool use_graph = mode == WenoLaunch::graph;
    if (use_graph && profile.enabled)
        throw std::runtime_error("Use nsys to profile graph replay; FP_PHASE_PROFILE splits RK stages.");
    const auto total_start = PhaseProfile::Clock::now();
    const auto setup_start = PhaseProfile::Clock::now();

    const std::size_t cell_count =
        static_cast<std::size_t>(grid.nx) * static_cast<std::size_t>(grid.ny);
    if (grid.nx <= 0 || grid.ny <= 0 || cell_count > INT_MAX)
        throw std::runtime_error("WENO-3 CFL requires 1..INT_MAX cells");
    const CflConfig cfl = weno_cfl_config(static_cast<int>(cell_count));
    options.validate_cfl(cfl);
    CflDiagnostics cfl_diagnostics;
    const std::size_t cell_bytes = sizeof(Conservative2D) * cell_count;
    const size_t field_bytes = ((cell_count + global.width - 1) / global.width)
                               * global.width * sizeof(Conservative2D);
    const double inv_dx = 1.0 / dx(grid);
    const double inv_dy = 1.0 / dy(grid);
    const int periodic_boundary = (config.boundary == "periodic") ? 1 : 0;

    Conservative2D* d_field = nullptr;
    Conservative2D* d_rhs1 = nullptr;
    Conservative2D* d_stage1 = nullptr;
    Conservative2D* d_rhs2 = nullptr;
    Conservative2D* d_stage2 = nullptr;
    Conservative2D* d_rhs3 = nullptr;
    Conservative2D* d_next = nullptr;
    CflWord* d_max_x = nullptr;
    CflWord* d_max_y = nullptr;
    double2* d_block_max = nullptr;

    auto release_buffers = [&](void*) {
        if (d_field) cudaFree(d_field);
        if (d_rhs1) cudaFree(d_rhs1);
        if (d_stage1) cudaFree(d_stage1);
        if (d_rhs2) cudaFree(d_rhs2);
        if (d_stage2) cudaFree(d_stage2);
        if (d_rhs3) cudaFree(d_rhs3);
        if (d_next) cudaFree(d_next);
        if (d_max_x) cudaFree(d_max_x);
        if (d_max_y && !paired_words) cudaFree(d_max_y);
        if (d_block_max) cudaFree(d_block_max);
    };

    // The owner also releases partial allocations and handles graph API errors.
    std::unique_ptr<void, decltype(release_buffers)> buffers(&profile, release_buffers);
    RkGraph graphs[2];
    if (cudaMalloc(&d_field, field_bytes) != cudaSuccess ||
        (!fuse_rk && cudaMalloc(&d_rhs1, field_bytes) != cudaSuccess) ||
        cudaMalloc(&d_stage1, field_bytes) != cudaSuccess ||
        (!fuse_rk && !fixed_stage && cudaMalloc(&d_rhs2, field_bytes) != cudaSuccess) ||
        cudaMalloc(&d_stage2, field_bytes) != cudaSuccess ||
        (!fuse_rk && !fixed_stage && cudaMalloc(&d_rhs3, field_bytes) != cudaSuccess) ||
        cudaMalloc(&d_next, field_bytes) != cudaSuccess ||
        cudaMalloc(&d_max_x, (paired_words ? 2 : 1) * sizeof(CflWord)) != cudaSuccess ||
        (!paired_words && cudaMalloc(&d_max_y, sizeof(CflWord)) != cudaSuccess) ||
        (cfl.two_stage() && cudaMalloc(&d_block_max, sizeof(double2) * cfl.blocks) != cudaSuccess)) {
        throw std::runtime_error("cudaMalloc failed in cuda_run_weno3_2d.");
    }

    if (paired_words) d_max_y = d_max_x + 1;
    std::vector<Conservative2D> constant;
    if (options.constant) constant.assign(cell_count, Conservative2D{1.,0.25,-0.125,2.5390625});
    // RHS1 is dead before the first stage and after the last stage. Reuse it
    // for the AoS host interface, without another full-grid allocation.
    auto convert = [&](FixedGlobal::Convert kernel, Conservative2D* src, Conservative2D* dst) {
        int n = static_cast<int>(cell_count);
        void* args[] = {&src, &dst, &n};
        check_cuda(cudaLaunchKernel(reinterpret_cast<void*>(kernel), dim3((cell_count+255)/256),
                                    dim3(256), args, 0, nullptr), "global layout conversion");
    };
    if (cudaMemcpy(global.id ? d_rhs1 : d_field, options.constant ? constant.data() : initial_state.cells.data(), cell_bytes, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        throw std::runtime_error("cudaMemcpy H2D failed in cuda_run_weno3_2d.");
    }
    if (global.id) convert(global.pack,d_rhs1,d_field);
    if (profile.enabled) {
        profile.setup_s += PhaseProfile::elapsed(setup_start);
    }

    double time = 0.0;
    int step = 0;

    const dim3 block2d(shape.bx,shape.by);
    const dim3 grid2d(
        (grid.nx + block2d.x - 1) / block2d.x,
        (grid.ny - 1) / (block2d.y * shape.outputs) + 1);
    if (fixed_stage)
        check_shape(fixed_stage,shape,grid2d,std::getenv("FP_OPT_PRINT") &&
                    std::string(std::getenv("FP_OPT_PRINT"))=="1",a11.carveout);
    else if (block_setting)
        check_shape(rhs_kernel, shape, grid2d, std::getenv("FP_OPT_PRINT") &&
                    std::string(std::getenv("FP_OPT_PRINT"))=="1",a11.carveout);
    const int block1d = kCflBlock;
    const int grid1d = static_cast<int>((cell_count + block1d - 1) / block1d);

    while (time < config.final_time && step < config.max_steps) {
        auto* cfl_events = cfl_diagnostics.begin();
        const auto cfl_start = PhaseProfile::Clock::now();
        launch_weno_cfl(cfl, d_field, static_cast<int>(cell_count), config.gamma,
                        d_max_x, d_max_y, d_block_max, nullptr, cfl_events, global.id, paired_words);

        CflWord bits[2];
        if (cudaMemcpy(bits, d_max_x, paired_words ? sizeof(bits) : sizeof(*bits),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            (!paired_words && cudaMemcpy(bits+1, d_max_y, sizeof(*bits),
                                          cudaMemcpyDeviceToHost) != cudaSuccess)) {
            throw std::runtime_error("CFL reduction copy failed in cuda_run_weno3_2d.");
        }
        const double max_x = cfl_decode(bits[0]), max_y = cfl_decode(bits[1]);

        const double spectral_sum =
            std::max(max_x, 1.0e-12) * inv_dx + std::max(max_y, 1.0e-12) * inv_dy;
        double dt = config.cfl / spectral_sum;
        dt = std::min(dt, config.final_time - time);
        if (profile.enabled) {
            profile.cfl_s += PhaseProfile::elapsed(cfl_start);
        }

        auto& graph = graphs[step % 2];
        const int count = static_cast<int>(cell_count);
        const bool changed_dt = graph.previous_dt != dt;
        auto rhs = [&](int node, const Conservative2D* field, Conservative2D* out) {
            const auto start = PhaseProfile::Clock::now();
            graph.submit_shared(node, use_graph, false, rhs_kernel,
                         grid2d, block2d, shape.dynamic, field, out, grid.nx, grid.ny,
                         config.gamma, inv_dx, inv_dy, periodic_boundary);
            if (profile.enabled) {
                check_cuda(cudaDeviceSynchronize(), "WENO-3 RHS");
                profile.spatial_fused_s += PhaseProfile::elapsed(start);
            }
        };
        auto update = [&](int node, auto kernel, auto... args) {
            const auto start = PhaseProfile::Clock::now();
            graph.submit(node, use_graph, changed_dt, kernel, grid1d, block1d, args...);
            if (mode == WenoLaunch::baseline || profile.enabled) {
                check_cuda(cudaDeviceSynchronize(), "WENO-3 stage update");
                if (profile.enabled) profile.state_update_s += PhaseProfile::elapsed(start);
            }
        };

        if (fixed_stage) {
            // No global RHS traffic. RHS1 is retained only for pack/unpack.
            auto advance = [&](int level, const Conservative2D* current, Conservative2D* out) {
                const auto start = PhaseProfile::Clock::now();
                graph.submit_shared(level,false,false,fixed_stage,grid2d,block2d,shape.dynamic,
                    d_field,current,out,grid.nx,grid.ny,config.gamma,inv_dx,inv_dy,periodic_boundary,dt,level);
                if (profile.enabled) {
                    check_cuda(cudaDeviceSynchronize(), "WENO-3 fixed fused stage");
                    profile.spatial_fused_s += PhaseProfile::elapsed(start);
                }
            };
            advance(0,d_field,d_stage1);
            advance(1,d_stage1,d_stage2);
            advance(2,d_stage2,d_next);
        } else if (fuse_rk) {
            auto stage = [&](int node, auto kernel, const Conservative2D* current, Conservative2D* out) {
                const auto start = PhaseProfile::Clock::now();
                graph.submit(node, use_graph, changed_dt, kernel, grid2d, block2d,
                             d_field, current, out, grid.nx, grid.ny, config.gamma,
                             inv_dx, inv_dy, periodic_boundary, dt);
                if (mode == WenoLaunch::baseline || profile.enabled) {
                    check_cuda(cudaDeviceSynchronize(), "WENO-3 fused stage");
                    if (profile.enabled) profile.spatial_fused_s += PhaseProfile::elapsed(start);
                }
            };
            stage(0, stage1_kernel, d_field, d_stage1);
            stage(1, stage2_kernel, d_stage1, d_stage2);
            stage(2, stage3_kernel, d_stage2, d_next);
        } else {
            rhs(0, d_field, d_rhs1);
            update(1, global.first, d_field, d_rhs1, d_stage1, count, dt);
            rhs(2, d_stage1, d_rhs2);
            update(3, global.middle, d_field, d_stage1, d_rhs2, d_stage2, count, dt);
            rhs(4, d_stage2, d_rhs3);
            update(5, global.last, d_field, d_stage2, d_rhs3, d_next, count, dt);
        }
        if (use_graph) graph.replay(dt);
        // Same-stream ordering protects the next CFL read. Its blocking copy
        // (or the final field copy) also reports deferred execution errors.
        if (mode != WenoLaunch::baseline && (!defer_wait || profile.enabled || cfl_events))
            check_cuda(cudaStreamSynchronize(nullptr), "WENO-3 step completion");

        std::swap(d_field, d_next);
        time += dt;
        ++step;
        cfl_diagnostics.end(step, time, max_x, max_y, dt, cfl.two_stage());
    }

    SimulationResult2D result;
    result.grid = grid;
    result.field.nx = grid.nx;
    result.field.ny = grid.ny;
    result.field.cells.resize(cell_count);
    const auto transfer_start = PhaseProfile::Clock::now();
    if (global.id) convert(global.unpack,d_field,d_rhs1);
    if (cudaMemcpy(result.field.cells.data(), global.id ? d_rhs1 : d_field, cell_bytes, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        throw std::runtime_error("Final cudaMemcpy D2H failed in cuda_run_weno3_2d.");
    }
    if (profile.enabled) {
        profile.transfer_s += PhaseProfile::elapsed(transfer_start);
    }

    const auto cleanup_start = PhaseProfile::Clock::now();
    buffers.reset();
    if (profile.enabled) {
        profile.setup_s += PhaseProfile::elapsed(cleanup_start);
    }
    result.final_time = time;
    result.steps = step;
    profile.total_s = PhaseProfile::elapsed(total_start);
    profile.print("weno3", config.backend, grid.nx, grid.ny, step);
    cfl_diagnostics.write();
    // Optional raw conserved state lets OPT-01 compare bits and check pressure
    // before the CSV writer applies the original primitive-variable floors.
    if (const char* path = std::getenv("FP_CUDA_CFL_STATE")) {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(result.field.cells.data()), cell_bytes);
        if (!out) throw std::runtime_error("Failed writing FP_CUDA_CFL_STATE");
    }
    return result;
}

}  // namespace fp
