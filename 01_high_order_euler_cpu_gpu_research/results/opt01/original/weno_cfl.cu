#include "weno_cfl.cuh"
#include "cfl_reduction.cuh"
#include "euler_2d.cuh"

namespace {

__device__ double fp_cuda_atomic_max_nonnegative_double(double* address, double value) {
    auto* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull;
    while (__longlong_as_double(old) < value) {
        const unsigned long long int assumed = old;
        old = atomicCAS(address_as_ull, assumed, __double_as_longlong(value));
        if (old == assumed) {
            break;
        }
    }
    return __longlong_as_double(old);
}

__global__ void fp_cuda_max_signal_speed_2d_kernel(const fp::Conservative2D* cells,
                                                   int n,
                                                   double gamma,
                                                   double* max_x,
                                                   double* max_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    fp_cuda_atomic_max_nonnegative_double(
        max_x, fp_cuda_max_signal_speed_x_2d(cells[idx], gamma));
    fp_cuda_atomic_max_nonnegative_double(
        max_y, fp_cuda_max_signal_speed_y_2d(cells[idx], gamma));
}

// All lanes participate, including the tail of a non-multiple-of-256 grid.
__global__ void fp_cuda_block_signal_speed_2d_kernel(const fp::Conservative2D* cells,
        int count, double gamma, double* max_x, double* max_y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double2 speed = make_double2(0., 0.);
    if (i < count) {
        const auto w = fp_cuda_conservative_to_primitive_2d(cells[i], gamma);
        const double c = fp_cuda_sound_speed_2d(w, gamma);
        speed = make_double2(fabs(w.u) + c, fabs(w.v) + c);
    }
    const double2 maximum = block_max_speed(speed);
    if (threadIdx.x == 0) {
        fp_cuda_atomic_max_nonnegative_double(max_x, maximum.x);
        fp_cuda_atomic_max_nonnegative_double(max_y, maximum.y);
    }
}

}  // namespace

namespace fp {

void launch_weno_cfl(bool block_reduce, int blocks, const fp::Conservative2D* cells,
                     int count, double gamma, double* max_x, double* max_y) {
    if (block_reduce)
        fp_cuda_block_signal_speed_2d_kernel<<<blocks, kCflBlock>>>(cells, count, gamma, max_x, max_y);
    else
        fp_cuda_max_signal_speed_2d_kernel<<<blocks, kCflBlock>>>(cells, count, gamma, max_x, max_y);
}

}  // namespace fp
