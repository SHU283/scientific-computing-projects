#include "cuda_backend.h"
#include "phase_profiler.h"
#include "split.cuh"
#include "fused.cuh"
#include "../common/rk_updates.cuh"
#include "../common/weno_cfl.cuh"
#include "../common/cfl_reduction.cuh"
#include "../common/weno_options.cuh"
#include <algorithm>
#include <stdexcept>

namespace fp {

SimulationResult2D cuda_run_weno2_2d(const RuntimeConfig& config,
                                     const Grid2D& grid,
                                     const Field2D& initial_state) {
    if (initial_state.nx != grid.nx || initial_state.ny != grid.ny) {
        throw std::runtime_error("2D initial state size does not match grid.");
    }

    const bool block_cfl = use_block_cfl();
    const bool fuse_rk = use_weno_rk_fusion();
    PhaseProfile profile;
    profile.enabled = PhaseProfile::requested();
    const auto total_start = PhaseProfile::Clock::now();
    const auto setup_start = PhaseProfile::Clock::now();

    const std::size_t cell_count = static_cast<std::size_t>(grid.nx) * static_cast<std::size_t>(grid.ny);
    const std::size_t cell_bytes = sizeof(Conservative2D) * cell_count;
    const double inv_dx = 1.0 / dx(grid);
    const double inv_dy = 1.0 / dy(grid);
    const int periodic_boundary = (config.boundary == "periodic") ? 1 : 0;

    Conservative2D* d_field = nullptr;
    Conservative2D* d_rhs1 = nullptr;
    Conservative2D* d_stage1 = nullptr;
    Conservative2D* d_rhs2 = nullptr;
    Conservative2D* d_next = nullptr;
    double* d_max_x = nullptr;
    double* d_max_y = nullptr;

    auto free_device_memory = [&]() {
        if (d_field) cudaFree(d_field);
        if (d_rhs1) cudaFree(d_rhs1);
        if (d_stage1) cudaFree(d_stage1);
        if (d_rhs2) cudaFree(d_rhs2);
        if (d_next) cudaFree(d_next);
        if (d_max_x) cudaFree(d_max_x);
        if (d_max_y) cudaFree(d_max_y);
    };

    if (cudaMalloc(&d_field, cell_bytes) != cudaSuccess ||
        (!fuse_rk && cudaMalloc(&d_rhs1, cell_bytes) != cudaSuccess) ||
        cudaMalloc(&d_stage1, cell_bytes) != cudaSuccess ||
        (!fuse_rk && cudaMalloc(&d_rhs2, cell_bytes) != cudaSuccess) ||
        cudaMalloc(&d_next, cell_bytes) != cudaSuccess ||
        cudaMalloc(&d_max_x, sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_max_y, sizeof(double)) != cudaSuccess) {
        free_device_memory();
        throw std::runtime_error("cudaMalloc failed in cuda_run_weno2_2d.");
    }

    if (cudaMemcpy(d_field, initial_state.cells.data(), cell_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        free_device_memory();
        throw std::runtime_error("cudaMemcpy H2D failed in cuda_run_weno2_2d.");
    }
    if (profile.enabled) {
        profile.setup_s += PhaseProfile::elapsed(setup_start);
    }

    double time = 0.0;
    int step = 0;

    const dim3 block2d(16, 16);
    const dim3 grid2d((grid.nx + block2d.x - 1) / block2d.x, (grid.ny + block2d.y - 1) / block2d.y);
    const int block1d = kCflBlock;
    const int grid1d = static_cast<int>((cell_count + block1d - 1) / block1d);

    while (time < config.final_time && step < config.max_steps) {
        const auto cfl_start = PhaseProfile::Clock::now();
        if (cudaMemset(d_max_x, 0, sizeof(double)) != cudaSuccess ||
            cudaMemset(d_max_y, 0, sizeof(double)) != cudaSuccess) {
            free_device_memory();
            throw std::runtime_error("CFL reduction reset failed in cuda_run_weno2_2d.");
        }

        launch_weno_cfl(block_cfl, grid1d, d_field, static_cast<int>(cell_count), config.gamma, d_max_x, d_max_y);

        double max_x = 0.0;
        double max_y = 0.0;
        if (cudaMemcpy(&max_x, d_max_x, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(&max_y, d_max_y, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_device_memory();
            throw std::runtime_error("CFL reduction copy failed in cuda_run_weno2_2d.");
        }

        const double max_speed =
            std::max(std::max(max_x, max_y), 1.0e-12);
        double dt =
            config.cfl * std::min(dx(grid), dy(grid)) / max_speed;
        dt = std::min(dt, config.final_time - time);
        if (profile.enabled) {
            profile.cfl_s += PhaseProfile::elapsed(cfl_start);
        }

        // Stage outputs stay separate because the next stencil reads neighboring cells.
        auto advance = [&](const Conservative2D* current, Conservative2D* rhs, Conservative2D* out,
                           auto fused_kernel, auto split_update) {
            const auto start = PhaseProfile::Clock::now();
            if (fuse_rk) {
                fused_kernel<<<grid2d, block2d>>>(d_field, current, out, grid.nx, grid.ny,
                    config.gamma, inv_dx, inv_dy, periodic_boundary, dt);
            } else {
                fp_cuda_weno2_rhs_2d_kernel<<<grid2d, block2d>>>(current, rhs, grid.nx, grid.ny,
                    config.gamma, inv_dx, inv_dy, periodic_boundary);
                if (profile.enabled) {
                    if (cudaDeviceSynchronize() != cudaSuccess) {
                        free_device_memory();
                        throw std::runtime_error("WENO-2 RHS failed.");
                    }
                    profile.spatial_fused_s += PhaseProfile::elapsed(start);
                }
            }
            const auto update_start = PhaseProfile::Clock::now();
            if (!fuse_rk) split_update();
            if (cudaDeviceSynchronize() != cudaSuccess) {
                free_device_memory();
                throw std::runtime_error("WENO-2 RK stage failed.");
            }
            if (profile.enabled) {
                if (fuse_rk) profile.spatial_fused_s += PhaseProfile::elapsed(start);
                else profile.state_update_s += PhaseProfile::elapsed(update_start);
            }
        };

        const int count = static_cast<int>(cell_count);
        advance(d_field, d_rhs1, d_stage1, weno2::fp_cuda_weno_fused_stage_2d_kernel<RkStage::euler>, [&] {
            fp_cuda_add_scaled_2d_kernel<<<grid1d, block1d>>>(d_field, d_rhs1, d_stage1, count, dt);
        });
        advance(d_stage1, d_rhs2, d_next, weno2::fp_cuda_weno_fused_stage_2d_kernel<RkStage::rk2_final>, [&] {
            fp_cuda_rk2_finalize_2d_kernel<<<grid1d, block1d>>>(d_field, d_stage1, d_rhs2, d_next, count, dt);
        });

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
    if (cudaMemcpy(result.field.cells.data(), d_field, cell_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        free_device_memory();
        throw std::runtime_error("Final cudaMemcpy D2H failed in cuda_run_weno2_2d.");
    }
    if (profile.enabled) {
        profile.transfer_s += PhaseProfile::elapsed(transfer_start);
    }

    const auto cleanup_start = PhaseProfile::Clock::now();
    free_device_memory();
    if (profile.enabled) {
        profile.setup_s += PhaseProfile::elapsed(cleanup_start);
    }

    result.final_time = time;
    result.steps = step;
    profile.total_s = PhaseProfile::elapsed(total_start);
    profile.print("weno2", config.backend, grid.nx, grid.ny, step);
    return result;
}

}  // namespace fp
