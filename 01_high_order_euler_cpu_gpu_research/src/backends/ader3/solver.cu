#include "cuda_backend.h"
#include "phase_profiler.h"
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace fp {

SimulationResult2D cuda_run_ader3_2d(
    const RuntimeConfig& config,
    const Grid2D& grid,
    const Field2D& initial_state) {
    if (initial_state.nx != grid.nx || initial_state.ny != grid.ny) {
        throw std::runtime_error("2D initial state size does not match grid.");
    }

    const bool block_cfl = use_block_cfl();
    PhaseProfile profile;
    profile.enabled = PhaseProfile::requested();
    const auto total_start = PhaseProfile::Clock::now();
    const auto setup_start = PhaseProfile::Clock::now();

    const std::size_t cell_count =
        static_cast<std::size_t>(grid.nx) * static_cast<std::size_t>(grid.ny);
    const std::size_t cell_bytes = sizeof(Conservative2D) * cell_count;
    const std::size_t flux_x_count =
        static_cast<std::size_t>(grid.nx + 1) *
        static_cast<std::size_t>(grid.ny);
    const std::size_t flux_y_count =
        static_cast<std::size_t>(grid.nx) *
        static_cast<std::size_t>(grid.ny + 1);
    const double cell_dx = dx(grid);
    const double cell_dy = dy(grid);
    const double inv_dx = 1.0 / cell_dx;
    const double inv_dy = 1.0 / cell_dy;
    const int periodic = config.boundary == "periodic" ? 1 : 0;

    Conservative2D* d_field = nullptr;
    Conservative2D* d_next = nullptr;
    Conservative2D* d_flux_x = nullptr;
    Conservative2D* d_flux_y = nullptr;
    double* d_max_x = nullptr;
    double* d_max_y = nullptr;
    int* d_invalid_cells = nullptr;
    int* d_diagnostics = nullptr;
    const bool diagnostics_enabled = std::getenv("FP_ADER3_DIAGNOSTICS") != nullptr;

    auto free_device_memory = [&]() {
        if (d_field) cudaFree(d_field);
        if (d_next) cudaFree(d_next);
        if (d_flux_x) cudaFree(d_flux_x);
        if (d_flux_y) cudaFree(d_flux_y);
        if (d_max_x) cudaFree(d_max_x);
        if (d_max_y) cudaFree(d_max_y);
        if (d_invalid_cells) cudaFree(d_invalid_cells);
        if (d_diagnostics) cudaFree(d_diagnostics);
    };

    if (cudaMalloc(&d_field, cell_bytes) != cudaSuccess ||
        cudaMalloc(&d_next, cell_bytes) != cudaSuccess ||
        cudaMalloc(
            &d_flux_x, sizeof(Conservative2D) * flux_x_count) != cudaSuccess ||
        cudaMalloc(
            &d_flux_y, sizeof(Conservative2D) * flux_y_count) != cudaSuccess ||
        cudaMalloc(&d_max_x, sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_max_y, sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_invalid_cells, sizeof(int)) != cudaSuccess) {
        free_device_memory();
        throw std::runtime_error("cudaMalloc failed in cuda_run_ader3_2d.");
    }
    if (diagnostics_enabled) {
        if (cudaMalloc(
                &d_diagnostics,
                sizeof(int) * kDiagCounterCount) != cudaSuccess ||
            cudaMemset(
                d_diagnostics,
                0,
                sizeof(int) * kDiagCounterCount) != cudaSuccess) {
            free_device_memory();
            throw std::runtime_error(
                "Diagnostics allocation failed in cuda_run_ader3_2d.");
        }
    }

    if (cudaMemcpy(
            d_field, initial_state.cells.data(), cell_bytes,
            cudaMemcpyHostToDevice) != cudaSuccess) {
        free_device_memory();
        throw std::runtime_error("cudaMemcpy H2D failed in cuda_run_ader3_2d.");
    }
    if (profile.enabled) {
        profile.setup_s += PhaseProfile::elapsed(setup_start);
    }

    const dim3 block2d(16, 16);
    const dim3 cell_grid(
        (grid.nx + block2d.x - 1) / block2d.x,
        (grid.ny + block2d.y - 1) / block2d.y);
    const dim3 flux_x_grid(
        (grid.nx + 1 + block2d.x - 1) / block2d.x,
        (grid.ny + block2d.y - 1) / block2d.y);
    const dim3 flux_y_grid(
        (grid.nx + block2d.x - 1) / block2d.x,
        (grid.ny + 1 + block2d.y - 1) / block2d.y);
    const int block1d = kCflBlock;
    const int grid1d =
        static_cast<int>((cell_count + block1d - 1) / block1d);

    double time = 0.0;
    int step = 0;
    int rejected_steps = 0;
    while (time < config.final_time && step < config.max_steps) {
        const auto cfl_start = PhaseProfile::Clock::now();
        if (cudaMemset(d_max_x, 0, sizeof(double)) != cudaSuccess ||
            cudaMemset(d_max_y, 0, sizeof(double)) != cudaSuccess) {
            free_device_memory();
            throw std::runtime_error(
                "CFL reduction reset failed in cuda_run_ader3_2d.");
        }
        if (block_cfl) {
            a3_block_signal_speed_kernel<<<grid1d, block1d>>>(
                d_field, static_cast<int>(cell_count), config.gamma,
                d_max_x, d_max_y);
        } else {
            a3_signal_speed_kernel<<<grid1d, block1d>>>(
                d_field, static_cast<int>(cell_count), config.gamma,
                d_max_x, d_max_y);
        }

        double max_x = 0.0;
        double max_y = 0.0;
        if (cudaMemcpy(
                &max_x, d_max_x, sizeof(double),
                cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(
                &max_y, d_max_y, sizeof(double),
                cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_device_memory();
            throw std::runtime_error(
                "CFL reduction copy failed in cuda_run_ader3_2d.");
        }
        double dt = config.cfl /
            (fmax(max_x, 1.0e-12) * inv_dx +
             fmax(max_y, 1.0e-12) * inv_dy);
        dt = std::min(dt, config.final_time - time);
        if (profile.enabled) {
            profile.cfl_s += PhaseProfile::elapsed(cfl_start);
        }

        bool accepted = false;
        for (int retry = 0; retry <= kMaximumStepRetries; ++retry) {
            const auto flux_x_start = PhaseProfile::Clock::now();
            a3_flux_x_kernel<<<flux_x_grid, block2d>>>(
                d_field, d_flux_x, grid.nx, grid.ny, periodic,
                config.gamma, dt, cell_dx, cell_dy, d_diagnostics);
            if (profile.enabled) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    free_device_memory();
                    throw std::runtime_error(
                        "ADER-3 x-flux kernel failed in cuda_run_ader3_2d.");
                }
                profile.flux_x_s += PhaseProfile::elapsed(flux_x_start);
            }
            const auto flux_y_start = PhaseProfile::Clock::now();
            a3_flux_y_kernel<<<flux_y_grid, block2d>>>(
                d_field, d_flux_y, grid.nx, grid.ny, periodic,
                config.gamma, dt, cell_dx, cell_dy, d_diagnostics);
            if (profile.enabled) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    free_device_memory();
                    throw std::runtime_error(
                        "ADER-3 y-flux kernel failed in cuda_run_ader3_2d.");
                }
                profile.flux_y_s += PhaseProfile::elapsed(flux_y_start);
            }
            const auto update_start = PhaseProfile::Clock::now();
            if (cudaMemset(d_invalid_cells, 0, sizeof(int)) != cudaSuccess) {
                free_device_memory();
                throw std::runtime_error(
                    "Validity reset failed in cuda_run_ader3_2d.");
            }
            a3_update_kernel<<<cell_grid, block2d>>>(
                d_field, d_flux_x, d_flux_y, d_next, grid.nx, grid.ny,
                dt * inv_dx, dt * inv_dy, config.gamma, d_invalid_cells);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                free_device_memory();
                throw std::runtime_error(
                    "ADER-3 kernels failed in cuda_run_ader3_2d.");
            }
            if (profile.enabled) {
                profile.state_update_s += PhaseProfile::elapsed(update_start);
            }

            int invalid_cells = 0;
            const auto admissibility_start = PhaseProfile::Clock::now();
            if (cudaMemcpy(
                    &invalid_cells, d_invalid_cells, sizeof(int),
                    cudaMemcpyDeviceToHost) != cudaSuccess) {
                free_device_memory();
                throw std::runtime_error(
                    "Validity copy failed in cuda_run_ader3_2d.");
            }
            if (profile.enabled) {
                profile.admissibility_s +=
                    PhaseProfile::elapsed(admissibility_start);
            }
            if (invalid_cells == 0) {
                accepted = true;
                break;
            }
            if (diagnostics_enabled) {
                ++rejected_steps;
            }
            if (profile.enabled) {
                ++profile.retries;
            }
            dt *= 0.5;
        }
        if (!accepted) {
            free_device_memory();
            throw std::runtime_error(
                "CUDA ADER-3 could not produce an admissible update.");
        }

        std::swap(d_field, d_next);
        time += dt;
        ++step;
    }

    if (step >= config.max_steps && time < config.final_time) {
        free_device_memory();
        throw std::runtime_error(
            "CUDA ADER-3 reached max_steps before final_time.");
    }

    int diagnostics[kDiagCounterCount] = {};
    if (d_diagnostics) {
        const auto diagnostics_transfer_start = PhaseProfile::Clock::now();
        if (cudaMemcpy(
                diagnostics,
                d_diagnostics,
                sizeof(int) * kDiagCounterCount,
                cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_device_memory();
            throw std::runtime_error(
                "Diagnostics copy failed in cuda_run_ader3_2d.");
        }
        if (profile.enabled) {
            profile.transfer_s +=
                PhaseProfile::elapsed(diagnostics_transfer_start);
        }
        diagnostics[kDiagRejectedSteps] = rejected_steps;
    }

    SimulationResult2D result;
    result.grid = grid;
    result.field.nx = grid.nx;
    result.field.ny = grid.ny;
    result.field.cells.resize(cell_count);
    const auto transfer_start = PhaseProfile::Clock::now();
    if (cudaMemcpy(
            result.field.cells.data(), d_field, cell_bytes,
            cudaMemcpyDeviceToHost) != cudaSuccess) {
        free_device_memory();
        throw std::runtime_error(
            "Final cudaMemcpy D2H failed in cuda_run_ader3_2d.");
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
    if (diagnostics_enabled) {
        std::cerr
            << "ADER3_DIAGNOSTICS backend=" << config.backend
            << " steps=" << step
            << " x_troubled_fallbacks=" << diagnostics[kDiagXInterfaceFallback]
            << " x_predictor_fallbacks=" << diagnostics[kDiagXPredictorFallback]
            << " y_troubled_fallbacks=" << diagnostics[kDiagYInterfaceFallback]
            << " y_predictor_fallbacks=" << diagnostics[kDiagYPredictorFallback]
            << " rejected_steps=" << diagnostics[kDiagRejectedSteps]
            << "\n";
    }
    profile.total_s = PhaseProfile::elapsed(total_start);
    profile.print("ader3", config.backend, grid.nx, grid.ny, step);
    return result;
}

}  // namespace fp
