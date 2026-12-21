#include "cuda_backend.h"
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>
#include <iostream>

namespace {

// CUDA smoke-test kernel: successful launch writes one to the output flag.
__global__ void fp_cuda_smoke_kernel(int* out_flag) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out_flag = 1;
    }
}

// Copy conservative states between device buffers.
__global__ void fp_cuda_copy_state_kernel(const fp::Conservative1D* in_state,
                                          fp::Conservative1D* out_state,
                                          int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out_state[idx] = in_state[idx];
    }
}

}  // namespace

namespace fp {

bool cuda_backend_compiled() {
    return true;
}

bool cuda_backend_probe() {
    const auto check = [](const char* operation, cudaError_t status) {
        if (status == cudaSuccess) {
            return true;
        }
        std::cerr << "CUDA probe failed at " << operation << ": "
                  << cudaGetErrorString(status) << " (code "
                  << static_cast<int>(status) << ")\n";
        return false;
    };

    int device_count = 0;
    if (!check("cudaGetDeviceCount", cudaGetDeviceCount(&device_count)) || device_count <= 0) {
        if (device_count <= 0) {
            std::cerr << "CUDA probe found no visible devices.\n";
        }
        return false;
    }
    if (!check("cudaSetDevice(0)", cudaSetDevice(0))) {
        return false;
    }

    int* device_flag = nullptr;
    int host_flag = 0;
    if (!check("cudaMalloc", cudaMalloc(&device_flag, sizeof(int)))) {
        return false;
    }

    if (!check("cudaMemset", cudaMemset(device_flag, 0, sizeof(int)))) {
        cudaFree(device_flag);
        return false;
    }

    cudaGetLastError();
    fp_cuda_smoke_kernel<<<1, 1>>>(device_flag);
    if (!check("smoke kernel launch", cudaGetLastError())) {
        cudaFree(device_flag);
        return false;
    }
    if (!check("cudaDeviceSynchronize", cudaDeviceSynchronize())) {
        cudaFree(device_flag);
        return false;
    }

    if (!check("cudaMemcpy D2H", cudaMemcpy(&host_flag, device_flag, sizeof(int), cudaMemcpyDeviceToHost))) {
        cudaFree(device_flag);
        return false;
    }

    if (!check("cudaFree", cudaFree(device_flag))) {
        return false;
    }
    if (host_flag != 1) {
        std::cerr << "CUDA probe kernel returned unexpected flag " << host_flag << ".\n";
    }
    return host_flag == 1;
}

std::string cuda_backend_summary() {
    int device_count = 0;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess) {
        return "CUDA compiled, but device query failed.";
    }

    std::ostringstream oss;
    oss << "CUDA compiled. Detected device count: " << device_count;
    return oss.str();
}

SimulationResult1D cuda_copy_1d_state(const RuntimeConfig& config,
                                      const std::vector<Conservative1D>& initial_state) {
    if (static_cast<int>(initial_state.size()) != config.nx) {
        throw std::runtime_error("Initial state size does not match config.nx.");
    }

    Conservative1D* d_in = nullptr;
    Conservative1D* d_out = nullptr;
    const std::size_t bytes = sizeof(Conservative1D) * initial_state.size();

    if (cudaMalloc(&d_in, bytes) != cudaSuccess || cudaMalloc(&d_out, bytes) != cudaSuccess) {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        throw std::runtime_error("cudaMalloc failed in cuda_copy_1d_state.");
    }

    if (cudaMemcpy(d_in, initial_state.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_in);
        cudaFree(d_out);
        throw std::runtime_error("cudaMemcpy H2D failed in cuda_copy_1d_state.");
    }

    const int block_size = 256;
    const int grid_size = (config.nx + block_size - 1) / block_size;
    fp_cuda_copy_state_kernel<<<grid_size, block_size>>>(d_in, d_out, config.nx);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(d_in);
        cudaFree(d_out);
        throw std::runtime_error("cudaDeviceSynchronize failed in cuda_copy_1d_state.");
    }

    SimulationResult1D result;
    result.cells.resize(initial_state.size());
    if (cudaMemcpy(result.cells.data(), d_out, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaFree(d_in);
        cudaFree(d_out);
        throw std::runtime_error("cudaMemcpy D2H failed in cuda_copy_1d_state.");
    }

    cudaFree(d_in);
    cudaFree(d_out);

    const double dx = (config.x_max - config.x_min) / static_cast<double>(config.nx);
    result.x.resize(config.nx);
    for (int i = 0; i < config.nx; ++i) {
        result.x[i] = config.x_min + (static_cast<double>(i) + 0.5) * dx;
    }
    result.final_time = 0.0;
    result.steps = 0;
    return result;
}

}  // namespace fp
