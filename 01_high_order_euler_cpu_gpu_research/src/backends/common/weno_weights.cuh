#pragma once

#include <cuda_runtime.h>

namespace {

// Small epsilon used in WENO nonlinear weights.
constexpr double kWenoEps = 1.0e-6;

__device__ double fp_cuda_nonlinear_weight_z(double beta, double tau, double linear_weight) {
    const double ratio = tau / (kWenoEps + beta);
    return linear_weight * (1.0 + ratio * ratio);
}

// Mapped WENO weight used after the nonlinear weights are formed.
__device__ double fp_cuda_mapped_weight(double omega, double linear_weight) {
    const double d = linear_weight;
    const double numerator = omega * (d + d * d - 3.0 * d * omega + omega * omega);
    const double denominator = d * d + omega * (1.0 - 2.0 * d);
    if (fabs(denominator) < 1.0e-14) {
        return omega;
    }
    return numerator / denominator;
}

}  // namespace
