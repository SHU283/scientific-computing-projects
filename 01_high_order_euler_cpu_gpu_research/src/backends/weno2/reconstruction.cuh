#pragma once

#include "../common/weno_weights.cuh"

namespace {

// Left-biased WENO-2 reconstruction used on the left side of an interface.
__device__ double fp_cuda_weno2_left_component(double um1, double u0, double up1) {
    const double beta0 = (u0 - um1) * (u0 - um1);
    const double beta1 = (up1 - u0) * (up1 - u0);
    const double tau = fabs(beta0 - beta1);

    double alpha0 = fp_cuda_nonlinear_weight_z(beta0, tau, 0.5);
    double alpha1 = fp_cuda_nonlinear_weight_z(beta1, tau, 0.5);
    double omega0 = alpha0 / (alpha0 + alpha1);
    double omega1 = alpha1 / (alpha0 + alpha1);
    omega0 = fp_cuda_mapped_weight(omega0, 0.5);
    omega1 = fp_cuda_mapped_weight(omega1, 0.5);
    const double omega_sum = omega0 + omega1;
    omega0 /= omega_sum;
    omega1 /= omega_sum;

    const double q0 = -0.5 * um1 + 1.5 * u0;
    const double q1 = 0.5 * u0 + 0.5 * up1;
    return omega0 * q0 + omega1 * q1;
}

// Right-biased WENO reconstruction used for the opposite side of an interface.
__device__ double fp_cuda_weno2_right_component(double u0, double up1, double up2) {
    const double beta0 = (up1 - u0) * (up1 - u0);
    const double beta1 = (up2 - up1) * (up2 - up1);
    const double tau = fabs(beta0 - beta1);

    double alpha0 = fp_cuda_nonlinear_weight_z(beta0, tau, 0.5);
    double alpha1 = fp_cuda_nonlinear_weight_z(beta1, tau, 0.5);
    double omega0 = alpha0 / (alpha0 + alpha1);
    double omega1 = alpha1 / (alpha0 + alpha1);
    omega0 = fp_cuda_mapped_weight(omega0, 0.5);
    omega1 = fp_cuda_mapped_weight(omega1, 0.5);
    const double omega_sum = omega0 + omega1;
    omega0 /= omega_sum;
    omega1 /= omega_sum;

    const double q0 = 0.5 * u0 + 0.5 * up1;
    const double q1 = 1.5 * up1 - 0.5 * up2;
    return omega0 * q0 + omega1 * q1;
}

}  // namespace
