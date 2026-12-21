#pragma once

#include "../common/weno_weights.cuh"
#include "../common/euler_2d.cuh"

namespace {

// Modes 0/1 are the original and the exact-zero guard. In modes 2/3,
// beta >= 0 and eps >= 1e-6 imply (tau/(eps+beta))^2 < 5.1e-17
// at this cutoff, safely below half an FP64 ulp at 1 (2^-53).
// Round-to-nearest therefore produces exactly 1 even with an FMA.
constexpr double kWenoUnitCutoff = 0x1p-47;
static_assert(kWenoEps >= 1.0e-6);

template<bool Right>
__device__ __forceinline__ double weno3_linear_mapped(double q0, double q1) {
    constexpr double d0 = Right ? 2.0/3.0 : 1.0/3.0;
    constexpr double d1 = Right ? 1.0/3.0 : 2.0/3.0;
    static_assert(d0 + d1 == 1.0);
    // Keep the original mapped-weight operation and final division.
    const double a = fp_cuda_mapped_weight(d0, d0);
    const double b = fp_cuda_mapped_weight(d1, d1);
    return (a*q0 + b*q1)/(a+b);
}

template<int WeightMode>
__device__ __forceinline__ double weno3_raw_weight(double beta, double tau, double d) {
    if constexpr (WeightMode == 1) {
        if (tau == 0.0) return d;
    } else if constexpr (WeightMode == 2) {
        if (tau <= kWenoUnitCutoff) return d;
    }
    return fp_cuda_nonlinear_weight_z(beta, tau, d);
}

template<bool WenoReciprocal = false, int WeightMode = 0>
__device__ double fp_cuda_weno3_left_component(double um1, double u0, double up1) {
    const double q0 = -0.5 * um1 + 1.5 * u0;
    const double q1 = 0.5 * u0 + 0.5 * up1;
    const double beta0 = (u0 - um1) * (u0 - um1);
    const double beta1 = (up1 - u0) * (up1 - u0);
    const double tau = fabs(beta0 - beta1);
    if constexpr (WeightMode == 3) {
        if (tau <= kWenoUnitCutoff) return weno3_linear_mapped<false>(q0,q1);
    }

    double omega0 = weno3_raw_weight<WeightMode>(beta0, tau, 1.0 / 3.0);
    double omega1 = weno3_raw_weight<WeightMode>(beta1, tau, 2.0 / 3.0);
    const double alpha_sum = omega0 + omega1;
    if constexpr (WenoReciprocal) {
        const double inv_sum = 1.0 / alpha_sum;
        omega0 = fp_cuda_mapped_weight(omega0 * inv_sum, 1.0 / 3.0);
        omega1 = fp_cuda_mapped_weight(omega1 * inv_sum, 2.0 / 3.0);
    } else {
        omega0 = fp_cuda_mapped_weight(omega0 / alpha_sum, 1.0 / 3.0);
        omega1 = fp_cuda_mapped_weight(omega1 / alpha_sum, 2.0 / 3.0);
    }
    return (omega0 * q0 + omega1 * q1) / (omega0 + omega1);
}

template<bool WenoReciprocal = false, int WeightMode = 0>
__device__ double fp_cuda_weno3_right_component(double u0, double up1, double up2) {
    const double q0 = 0.5 * u0 + 0.5 * up1;
    const double q1 = 1.5 * up1 - 0.5 * up2;
    const double beta0 = (up1 - u0) * (up1 - u0);
    const double beta1 = (up2 - up1) * (up2 - up1);
    const double tau = fabs(beta0 - beta1);
    if constexpr (WeightMode == 3) {
        if (tau <= kWenoUnitCutoff) return weno3_linear_mapped<true>(q0,q1);
    }

    double omega0 = weno3_raw_weight<WeightMode>(beta0, tau, 2.0 / 3.0);
    double omega1 = weno3_raw_weight<WeightMode>(beta1, tau, 1.0 / 3.0);
    const double alpha_sum = omega0 + omega1;
    if constexpr (WenoReciprocal) {
        const double inv_sum = 1.0 / alpha_sum;
        omega0 = fp_cuda_mapped_weight(omega0 * inv_sum, 2.0 / 3.0);
        omega1 = fp_cuda_mapped_weight(omega1 * inv_sum, 1.0 / 3.0);
    } else {
        omega0 = fp_cuda_mapped_weight(omega0 / alpha_sum, 2.0 / 3.0);
        omega1 = fp_cuda_mapped_weight(omega1 / alpha_sum, 1.0 / 3.0);
    }
    return (omega0 * q0 + omega1 * q1) / (omega0 + omega1);
}

template<bool WenoReciprocal = false, int WeightMode = 0>
__device__ __forceinline__ fp::Conservative2D weno3_left_state(
    const fp::Conservative2D& um1, const fp::Conservative2D& u0, const fp::Conservative2D& up1) {
    return {fp_cuda_weno3_left_component<WenoReciprocal,WeightMode>(um1.rho, u0.rho, up1.rho),
            fp_cuda_weno3_left_component<WenoReciprocal,WeightMode>(um1.mom_x, u0.mom_x, up1.mom_x),
            fp_cuda_weno3_left_component<WenoReciprocal,WeightMode>(um1.mom_y, u0.mom_y, up1.mom_y),
            fp_cuda_weno3_left_component<WenoReciprocal,WeightMode>(um1.energy, u0.energy, up1.energy)};
}

template<bool WenoReciprocal = false, int WeightMode = 0>
__device__ __forceinline__ fp::Conservative2D weno3_right_state(
    const fp::Conservative2D& u0, const fp::Conservative2D& up1, const fp::Conservative2D& up2) {
    return {fp_cuda_weno3_right_component<WenoReciprocal,WeightMode>(u0.rho, up1.rho, up2.rho),
            fp_cuda_weno3_right_component<WenoReciprocal,WeightMode>(u0.mom_x, up1.mom_x, up2.mom_x),
            fp_cuda_weno3_right_component<WenoReciprocal,WeightMode>(u0.mom_y, up1.mom_y, up2.mom_y),
            fp_cuda_weno3_right_component<WenoReciprocal,WeightMode>(u0.energy, up1.energy, up2.energy)};
}

// A01 shares only the central stencil. Each side keeps its own tau and mapped weights.
template<bool WenoReciprocal, bool Right>
__device__ __forceinline__ double weno3_blend_face(double q0, double q1, double beta0, double beta1) {
    constexpr double d0 = Right ? 2.0 / 3.0 : 1.0 / 3.0;
    constexpr double d1 = Right ? 1.0 / 3.0 : 2.0 / 3.0;
    const double tau = fabs(beta0 - beta1);
    double omega0 = fp_cuda_nonlinear_weight_z(beta0, tau, d0);
    double omega1 = fp_cuda_nonlinear_weight_z(beta1, tau, d1);
    const double alpha_sum = omega0 + omega1;
    if constexpr (WenoReciprocal) {
        const double inv_sum = 1.0 / alpha_sum;
        omega0 = fp_cuda_mapped_weight(omega0 * inv_sum, d0);
        omega1 = fp_cuda_mapped_weight(omega1 * inv_sum, d1);
    } else {
        omega0 = fp_cuda_mapped_weight(omega0 / alpha_sum, d0);
        omega1 = fp_cuda_mapped_weight(omega1 / alpha_sum, d1);
    }
    return (omega0 * q0 + omega1 * q1) / (omega0 + omega1);
}

template<bool WenoReciprocal>
__device__ __forceinline__ void weno3_reuse_component(
    double m, double u, double p, double pp, double& left, double& right) {
    const double mid = 0.5 * u + 0.5 * p;
    const double beta = (p - u) * (p - u);
    left = weno3_blend_face<WenoReciprocal, false>(
        -0.5 * m + 1.5 * u, mid, (u - m) * (u - m), beta);
    right = weno3_blend_face<WenoReciprocal, true>(
        mid, 1.5 * p - 0.5 * pp, beta, (pp - p) * (pp - p));
}

template<bool WenoReciprocal>
__device__ __forceinline__ void weno3_reuse_face(
    const fp::Conservative2D& m, const fp::Conservative2D& u,
    const fp::Conservative2D& p, const fp::Conservative2D& pp,
    fp::Conservative2D& left, fp::Conservative2D& right) {
    weno3_reuse_component<WenoReciprocal>(m.rho, u.rho, p.rho, pp.rho, left.rho, right.rho);
    weno3_reuse_component<WenoReciprocal>(m.mom_x, u.mom_x, p.mom_x, pp.mom_x, left.mom_x, right.mom_x);
    weno3_reuse_component<WenoReciprocal>(m.mom_y, u.mom_y, p.mom_y, pp.mom_y, left.mom_y, right.mom_y);
    weno3_reuse_component<WenoReciprocal>(m.energy, u.energy, p.energy, pp.energy, left.energy, right.energy);
}

__device__ fp::Conservative2D fp_cuda_weno3_left_state_x_2d(const fp::Conservative2D* cells,
                                                            int nx,
                                                            int ny,
                                                            int i,
                                                            int j,
                                                            int periodic_boundary) {
    const fp::Conservative2D um1 = fp_cuda_sample_cell_2d(cells, nx, ny, i - 1, j, periodic_boundary);
    const fp::Conservative2D u0 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D up1 = fp_cuda_sample_cell_2d(cells, nx, ny, i + 1, j, periodic_boundary);
    return weno3_left_state(um1, u0, up1);
}

__device__ fp::Conservative2D fp_cuda_weno3_right_state_x_2d(const fp::Conservative2D* cells,
                                                             int nx,
                                                             int ny,
                                                             int i,
                                                             int j,
                                                             int periodic_boundary) {
    const fp::Conservative2D u0 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D up1 = fp_cuda_sample_cell_2d(cells, nx, ny, i + 1, j, periodic_boundary);
    const fp::Conservative2D up2 = fp_cuda_sample_cell_2d(cells, nx, ny, i + 2, j, periodic_boundary);
    return weno3_right_state(u0, up1, up2);
}

__device__ fp::Conservative2D fp_cuda_weno3_left_state_y_2d(const fp::Conservative2D* cells,
                                                            int nx,
                                                            int ny,
                                                            int i,
                                                            int j,
                                                            int periodic_boundary) {
    const fp::Conservative2D um1 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j - 1, periodic_boundary);
    const fp::Conservative2D u0 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D up1 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j + 1, periodic_boundary);
    return weno3_left_state(um1, u0, up1);
}

__device__ fp::Conservative2D fp_cuda_weno3_right_state_y_2d(const fp::Conservative2D* cells,
                                                             int nx,
                                                             int ny,
                                                             int i,
                                                             int j,
                                                             int periodic_boundary) {
    const fp::Conservative2D u0 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D up1 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j + 1, periodic_boundary);
    const fp::Conservative2D up2 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j + 2, periodic_boundary);
    return weno3_right_state(u0, up1, up2);
}

__device__ __forceinline__ fp::Conservative2D weno3_flux_divergence(
    const fp::Conservative2D& flux_x_plus, const fp::Conservative2D& flux_x_minus,
    const fp::Conservative2D& flux_y_plus, const fp::Conservative2D& flux_y_minus,
    double inv_dx, double inv_dy) {
    fp::Conservative2D rhs;
    rhs.rho =
        -inv_dx * (flux_x_plus.rho - flux_x_minus.rho) -
        inv_dy * (flux_y_plus.rho - flux_y_minus.rho);
    rhs.mom_x =
        -inv_dx * (flux_x_plus.mom_x - flux_x_minus.mom_x) -
        inv_dy * (flux_y_plus.mom_x - flux_y_minus.mom_x);
    rhs.mom_y =
        -inv_dx * (flux_x_plus.mom_y - flux_x_minus.mom_y) -
        inv_dy * (flux_y_plus.mom_y - flux_y_minus.mom_y);
    rhs.energy =
        -inv_dx * (flux_x_plus.energy - flux_x_minus.energy) -
        inv_dy * (flux_y_plus.energy - flux_y_minus.energy);
    return rhs;
}

__device__ __forceinline__ fp::Conservative2D weno3_cell_rhs(
    const fp::Conservative2D* cells, int nx, int ny, int i, int j,
    double gamma, double inv_dx, double inv_dy, int periodic_boundary) {
    fp::Conservative2D left_plus =
        fp_cuda_weno3_left_state_x_2d(cells, nx, ny, i, j, periodic_boundary);
    fp::Conservative2D right_plus =
        fp_cuda_weno3_right_state_x_2d(cells, nx, ny, i, j, periodic_boundary);
    if (!fp_cuda_is_admissible_2d(left_plus, gamma)) {
        left_plus = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    }
    if (!fp_cuda_is_admissible_2d(right_plus, gamma)) {
        right_plus = fp_cuda_sample_cell_2d(cells, nx, ny, i + 1, j, periodic_boundary);
    }
    const fp::Conservative2D flux_x_plus =
        fp_cuda_hllc_flux_x_2d(left_plus, right_plus, gamma);

    fp::Conservative2D left_minus =
        fp_cuda_weno3_left_state_x_2d(cells, nx, ny, i - 1, j, periodic_boundary);
    fp::Conservative2D right_minus =
        fp_cuda_weno3_right_state_x_2d(cells, nx, ny, i - 1, j, periodic_boundary);
    if (!fp_cuda_is_admissible_2d(left_minus, gamma)) {
        left_minus = fp_cuda_sample_cell_2d(cells, nx, ny, i - 1, j, periodic_boundary);
    }
    if (!fp_cuda_is_admissible_2d(right_minus, gamma)) {
        right_minus = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    }
    const fp::Conservative2D flux_x_minus =
        fp_cuda_hllc_flux_x_2d(left_minus, right_minus, gamma);

    fp::Conservative2D bottom_plus =
        fp_cuda_weno3_left_state_y_2d(cells, nx, ny, i, j, periodic_boundary);
    fp::Conservative2D top_plus =
        fp_cuda_weno3_right_state_y_2d(cells, nx, ny, i, j, periodic_boundary);
    if (!fp_cuda_is_admissible_2d(bottom_plus, gamma)) {
        bottom_plus = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    }
    if (!fp_cuda_is_admissible_2d(top_plus, gamma)) {
        top_plus = fp_cuda_sample_cell_2d(cells, nx, ny, i, j + 1, periodic_boundary);
    }
    const fp::Conservative2D flux_y_plus =
        fp_cuda_hllc_flux_y_2d(bottom_plus, top_plus, gamma);

    fp::Conservative2D bottom_minus =
        fp_cuda_weno3_left_state_y_2d(cells, nx, ny, i, j - 1, periodic_boundary);
    fp::Conservative2D top_minus =
        fp_cuda_weno3_right_state_y_2d(cells, nx, ny, i, j - 1, periodic_boundary);
    if (!fp_cuda_is_admissible_2d(bottom_minus, gamma)) {
        bottom_minus = fp_cuda_sample_cell_2d(cells, nx, ny, i, j - 1, periodic_boundary);
    }
    if (!fp_cuda_is_admissible_2d(top_minus, gamma)) {
        top_minus = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    }
    const fp::Conservative2D flux_y_minus =
        fp_cuda_hllc_flux_y_2d(bottom_minus, top_minus, gamma);

    return weno3_flux_divergence(flux_x_plus, flux_x_minus, flux_y_plus, flux_y_minus, inv_dx, inv_dy);
}

}  // namespace
