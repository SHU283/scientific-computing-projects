#include "cuda_backend.h"
#include "phase_profiler.h"
#include "split.cuh"
#include "fused.cuh"
#include "../common/rk_updates.cuh"
#include "../common/weno_cfl.cuh"
#include "../common/cfl_reduction.cuh"
#include "../common/weno_options.cuh"
#include "launch.cuh"
#include <memory>
#include <algorithm>
#include <stdexcept>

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

}  // namespace

namespace fp {

SimulationResult2D cuda_run_weno3_2d(const RuntimeConfig& config,
                                     const Grid2D& grid,
                                     const Field2D& initial_state) {
    if (initial_state.nx != grid.nx || initial_state.ny != grid.ny) {
        throw std::runtime_error("2D initial state size does not match grid.");
    }

    const bool block_cfl = use_block_cfl();
    const bool fuse_rk = use_weno_rk_fusion();
    PhaseProfile profile;
    profile.enabled = PhaseProfile::requested();
    const WenoLaunch mode = weno3_launch_mode();
    const WenoTile tile = weno3_tile_mode();
    const auto rhs_kernel = select_weno3_kernel(tile, fp_cuda_weno3_rhs_2d_kernel,
                            fp_cuda_weno3_tiled_rhs_kernel<false>, fp_cuda_weno3_tiled_rhs_kernel<true>);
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
    const std::size_t cell_bytes = sizeof(Conservative2D) * cell_count;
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
    double* d_max_x = nullptr;
    double* d_max_y = nullptr;

    auto release_buffers = [&](void*) {
        if (d_field) cudaFree(d_field);
        if (d_rhs1) cudaFree(d_rhs1);
        if (d_stage1) cudaFree(d_stage1);
        if (d_rhs2) cudaFree(d_rhs2);
        if (d_stage2) cudaFree(d_stage2);
        if (d_rhs3) cudaFree(d_rhs3);
        if (d_next) cudaFree(d_next);
        if (d_max_x) cudaFree(d_max_x);
        if (d_max_y) cudaFree(d_max_y);
    };

    // The owner also releases partial allocations and handles graph API errors.
    std::unique_ptr<void, decltype(release_buffers)> buffers(&profile, release_buffers);
    RkGraph graphs[2];
    if (cudaMalloc(&d_field, cell_bytes) != cudaSuccess ||
        (!fuse_rk && cudaMalloc(&d_rhs1, cell_bytes) != cudaSuccess) ||
        cudaMalloc(&d_stage1, cell_bytes) != cudaSuccess ||
        (!fuse_rk && cudaMalloc(&d_rhs2, cell_bytes) != cudaSuccess) ||
        cudaMalloc(&d_stage2, cell_bytes) != cudaSuccess ||
        (!fuse_rk && cudaMalloc(&d_rhs3, cell_bytes) != cudaSuccess) ||
        cudaMalloc(&d_next, cell_bytes) != cudaSuccess ||
        cudaMalloc(&d_max_x, sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_max_y, sizeof(double)) != cudaSuccess) {
        throw std::runtime_error("cudaMalloc failed in cuda_run_weno3_2d.");
    }

    if (cudaMemcpy(d_field, initial_state.cells.data(), cell_bytes, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        throw std::runtime_error("cudaMemcpy H2D failed in cuda_run_weno3_2d.");
    }
    if (profile.enabled) {
        profile.setup_s += PhaseProfile::elapsed(setup_start);
    }

    double time = 0.0;
    int step = 0;

    const dim3 block2d(kWenoTileSide, kWenoTileSide);
    const dim3 grid2d(
        (grid.nx + block2d.x - 1) / block2d.x,
        (grid.ny + block2d.y - 1) / block2d.y);
    const int block1d = kCflBlock;
    const int grid1d = static_cast<int>((cell_count + block1d - 1) / block1d);

    while (time < config.final_time && step < config.max_steps) {
        const auto cfl_start = PhaseProfile::Clock::now();
        if (cudaMemset(d_max_x, 0, sizeof(double)) != cudaSuccess ||
            cudaMemset(d_max_y, 0, sizeof(double)) != cudaSuccess) {
            throw std::runtime_error("CFL reduction reset failed in cuda_run_weno3_2d.");
        }

        launch_weno_cfl(block_cfl, grid1d, d_field, static_cast<int>(cell_count), config.gamma, d_max_x, d_max_y);

        double max_x = 0.0;
        double max_y = 0.0;
        if (cudaMemcpy(&max_x, d_max_x, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(&max_y, d_max_y, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("CFL reduction copy failed in cuda_run_weno3_2d.");
        }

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
            graph.submit(node, use_graph, false, rhs_kernel,
                         grid2d, block2d, field, out, grid.nx, grid.ny,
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

        if (fuse_rk) {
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
            update(1, fp_cuda_add_scaled_2d_kernel, d_field, d_rhs1, d_stage1, count, dt);
            rhs(2, d_stage1, d_rhs2);
            update(3, fp_cuda_rk3_stage2_2d_kernel, d_field, d_stage1, d_rhs2, d_stage2, count, dt);
            rhs(4, d_stage2, d_rhs3);
            update(5, fp_cuda_rk3_finalize_2d_kernel, d_field, d_stage2, d_rhs3, d_next, count, dt);
        }
        if (use_graph) graph.replay(dt);
        if (mode != WenoLaunch::baseline)
            check_cuda(cudaStreamSynchronize(nullptr), "WENO-3 step completion");

        std::swap(d_field, d_next);
        time += dt;
        ++step;
    }

    SimulationResult2D result;
    result.grid = grid;
    result.field.nx = grid.nx;
    result.field.ny = grid.ny;
    result.field.cells.resize(cell_count);
    const auto transfer_start = PhaseProfile::Clock::now();
    if (cudaMemcpy(result.field.cells.data(), d_field, cell_bytes, cudaMemcpyDeviceToHost) !=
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
    return result;
}

}  // namespace fp
