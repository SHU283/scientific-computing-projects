#pragma once

#include "reconstruction.cuh"
#include "../common/euler_2d.cuh"

namespace {

__device__ fp::Conservative2D fp_cuda_weno2_left_state_x_2d(const fp::Conservative2D* cells,
                                                            int nx,
                                                            int ny,
                                                            int i,
                                                            int j,
                                                            int periodic_boundary) {
    const fp::Conservative2D um1 = fp_cuda_sample_cell_2d(cells, nx, ny, i - 1, j, periodic_boundary);
    const fp::Conservative2D u0 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D up1 = fp_cuda_sample_cell_2d(cells, nx, ny, i + 1, j, periodic_boundary);
    return {fp_cuda_weno2_left_component(um1.rho, u0.rho, up1.rho),
            fp_cuda_weno2_left_component(um1.mom_x, u0.mom_x, up1.mom_x),
            fp_cuda_weno2_left_component(um1.mom_y, u0.mom_y, up1.mom_y),
            fp_cuda_weno2_left_component(um1.energy, u0.energy, up1.energy)};
}

__device__ fp::Conservative2D fp_cuda_weno2_right_state_x_2d(const fp::Conservative2D* cells,
                                                             int nx,
                                                             int ny,
                                                             int i,
                                                             int j,
                                                             int periodic_boundary) {
    const fp::Conservative2D u0 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D up1 = fp_cuda_sample_cell_2d(cells, nx, ny, i + 1, j, periodic_boundary);
    const fp::Conservative2D up2 = fp_cuda_sample_cell_2d(cells, nx, ny, i + 2, j, periodic_boundary);
    return {fp_cuda_weno2_right_component(u0.rho, up1.rho, up2.rho),
            fp_cuda_weno2_right_component(u0.mom_x, up1.mom_x, up2.mom_x),
            fp_cuda_weno2_right_component(u0.mom_y, up1.mom_y, up2.mom_y),
            fp_cuda_weno2_right_component(u0.energy, up1.energy, up2.energy)};
}

__device__ fp::Conservative2D fp_cuda_weno2_left_state_y_2d(const fp::Conservative2D* cells,
                                                            int nx,
                                                            int ny,
                                                            int i,
                                                            int j,
                                                            int periodic_boundary) {
    const fp::Conservative2D um1 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j - 1, periodic_boundary);
    const fp::Conservative2D u0 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D up1 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j + 1, periodic_boundary);
    return {fp_cuda_weno2_left_component(um1.rho, u0.rho, up1.rho),
            fp_cuda_weno2_left_component(um1.mom_x, u0.mom_x, up1.mom_x),
            fp_cuda_weno2_left_component(um1.mom_y, u0.mom_y, up1.mom_y),
            fp_cuda_weno2_left_component(um1.energy, u0.energy, up1.energy)};
}

__device__ fp::Conservative2D fp_cuda_weno2_right_state_y_2d(const fp::Conservative2D* cells,
                                                             int nx,
                                                             int ny,
                                                             int i,
                                                             int j,
                                                             int periodic_boundary) {
    const fp::Conservative2D u0 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D up1 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j + 1, periodic_boundary);
    const fp::Conservative2D up2 = fp_cuda_sample_cell_2d(cells, nx, ny, i, j + 2, periodic_boundary);
    return {fp_cuda_weno2_right_component(u0.rho, up1.rho, up2.rho),
            fp_cuda_weno2_right_component(u0.mom_x, up1.mom_x, up2.mom_x),
            fp_cuda_weno2_right_component(u0.mom_y, up1.mom_y, up2.mom_y),
             fp_cuda_weno2_right_component(u0.energy, up1.energy, up2.energy)};
}

__device__ __forceinline__ fp::Conservative2D weno2_cell_rhs(
    const fp::Conservative2D* cells, int nx, int ny, int i, int j,
    double gamma, double inv_dx, double inv_dy, int periodic_boundary) {
    const fp::Conservative2D left_plus =
        fp_cuda_weno2_left_state_x_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D right_plus =
        fp_cuda_weno2_right_state_x_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D flux_x_plus = fp_cuda_hllc_flux_x_2d(left_plus, right_plus, gamma);

    const fp::Conservative2D left_minus =
        fp_cuda_weno2_left_state_x_2d(cells, nx, ny, i - 1, j, periodic_boundary);
    const fp::Conservative2D right_minus =
        fp_cuda_weno2_right_state_x_2d(cells, nx, ny, i - 1, j, periodic_boundary);
    const fp::Conservative2D flux_x_minus = fp_cuda_hllc_flux_x_2d(left_minus, right_minus, gamma);

    const fp::Conservative2D bottom_plus =
        fp_cuda_weno2_left_state_y_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D top_plus =
        fp_cuda_weno2_right_state_y_2d(cells, nx, ny, i, j, periodic_boundary);
    const fp::Conservative2D flux_y_plus = fp_cuda_hllc_flux_y_2d(bottom_plus, top_plus, gamma);

    const fp::Conservative2D bottom_minus =
        fp_cuda_weno2_left_state_y_2d(cells, nx, ny, i, j - 1, periodic_boundary);
    const fp::Conservative2D top_minus =
        fp_cuda_weno2_right_state_y_2d(cells, nx, ny, i, j - 1, periodic_boundary);
    const fp::Conservative2D flux_y_minus = fp_cuda_hllc_flux_y_2d(bottom_minus, top_minus, gamma);

    fp::Conservative2D rhs;
    rhs.rho = -inv_dx * (flux_x_plus.rho - flux_x_minus.rho) - inv_dy * (flux_y_plus.rho - flux_y_minus.rho);
    rhs.mom_x =
        -inv_dx * (flux_x_plus.mom_x - flux_x_minus.mom_x) - inv_dy * (flux_y_plus.mom_x - flux_y_minus.mom_x);
    rhs.mom_y =
        -inv_dx * (flux_x_plus.mom_y - flux_x_minus.mom_y) - inv_dy * (flux_y_plus.mom_y - flux_y_minus.mom_y);
    rhs.energy = -inv_dx * (flux_x_plus.energy - flux_x_minus.energy) -
                      inv_dy * (flux_y_plus.energy - flux_y_minus.energy);
    return rhs;
}

}  // namespace
