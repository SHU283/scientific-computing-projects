#pragma once

#include "euler2d.h"
#include "fixed_field.cuh"
#include <cuda_runtime.h>

namespace {

constexpr double kMinPositive = 1.0e-12;

// A04 changes only the two velocity divisions, after applying the density floor.
// Keep the original divisions for CFL and every caller that does not opt in.
template<bool RhoReciprocal = false>
__device__ fp::Primitive2D fp_cuda_conservative_to_primitive_2d(const fp::Conservative2D& u, double gamma) {
    const double rho = fmax(u.rho, kMinPositive);
    double vel_x, vel_y;
    if constexpr (RhoReciprocal) {
        const double inv_rho = 1.0 / rho;
        vel_x = u.mom_x * inv_rho;
        vel_y = u.mom_y * inv_rho;
    } else {
        vel_x = u.mom_x / rho;
        vel_y = u.mom_y / rho;
    }
    const double kinetic = 0.5 * rho * (vel_x * vel_x + vel_y * vel_y);
    const double pressure = fmax((gamma - 1.0) * (u.energy - kinetic), kMinPositive);
    return {rho, vel_x, vel_y, pressure};
}

// Physical x-flux for the 2D Euler equations.
__device__ __forceinline__ fp::Conservative2D fp_cuda_physical_flux_x_from_primitive(
    const fp::Conservative2D& u, const fp::Primitive2D& w) {
    return {u.mom_x, u.mom_x * w.u + w.p, u.mom_y * w.u, (u.energy + w.p) * w.u};
}

template<bool RhoReciprocal = false>
__device__ fp::Conservative2D fp_cuda_physical_flux_x_2d(const fp::Conservative2D& u, double gamma) {
    const fp::Primitive2D w = fp_cuda_conservative_to_primitive_2d<RhoReciprocal>(u, gamma);
    return fp_cuda_physical_flux_x_from_primitive(u, w);
}

// Physical y-flux for the 2D Euler equations.
__device__ __forceinline__ fp::Conservative2D fp_cuda_physical_flux_y_from_primitive(
    const fp::Conservative2D& u, const fp::Primitive2D& w) {
    return {u.mom_y, u.mom_x * w.v, u.mom_y * w.v + w.p, (u.energy + w.p) * w.v};
}

template<bool RhoReciprocal = false>
__device__ fp::Conservative2D fp_cuda_physical_flux_y_2d(const fp::Conservative2D& u, double gamma) {
    const fp::Primitive2D w = fp_cuda_conservative_to_primitive_2d<RhoReciprocal>(u, gamma);
    return fp_cuda_physical_flux_y_from_primitive(u, w);
}

__device__ double fp_cuda_sound_speed_2d(const fp::Primitive2D& w, double gamma) {
    return sqrt(gamma * w.p / w.rho);
}

template<bool RhoReciprocal = false>
__device__ double fp_cuda_max_signal_speed_x_2d(const fp::Conservative2D& u, double gamma) {
    const fp::Primitive2D w = fp_cuda_conservative_to_primitive_2d<RhoReciprocal>(u, gamma);
    return fabs(w.u) + fp_cuda_sound_speed_2d(w, gamma);
}

template<bool RhoReciprocal = false>
__device__ double fp_cuda_max_signal_speed_y_2d(const fp::Conservative2D& u, double gamma) {
    const fp::Primitive2D w = fp_cuda_conservative_to_primitive_2d<RhoReciprocal>(u, gamma);
    return fabs(w.v) + fp_cuda_sound_speed_2d(w, gamma);
}

// A03 reuses the wave-speed primitive. A05 evaluates only the selected flux,
// except in the degenerate two-sided fallback. Both are independent of A04.
template<bool RhoReciprocal = false, bool PrimitiveReuse = false, bool LazyFlux = false>
__device__ fp::Conservative2D fp_cuda_hllc_flux_x_2d(const fp::Conservative2D& left,
                                                     const fp::Conservative2D& right,
                                                     double gamma) {
    const fp::Primitive2D wl = fp_cuda_conservative_to_primitive_2d<RhoReciprocal>(left, gamma);
    const fp::Primitive2D wr = fp_cuda_conservative_to_primitive_2d<RhoReciprocal>(right, gamma);
    const double cl = fp_cuda_sound_speed_2d(wl, gamma);
    const double cr = fp_cuda_sound_speed_2d(wr, gamma);
    const double s_l = fmin(wl.u - cl, wr.u - cr);
    const double s_r = fmax(wl.u + cl, wr.u + cr);
    const auto physical = [gamma](const fp::Conservative2D& q, const fp::Primitive2D& w) {
        if constexpr (PrimitiveReuse) return fp_cuda_physical_flux_x_from_primitive(q, w);
        else return fp_cuda_physical_flux_x_2d<RhoReciprocal>(q, gamma);
    };
    fp::Conservative2D f_l, f_r;
    if constexpr (!LazyFlux) {
        f_l = physical(left, wl);
        f_r = physical(right, wr);
    }

    if (s_l >= 0.0) {
        if constexpr (LazyFlux) return physical(left, wl);
        else return f_l;
    }
    if (s_r <= 0.0) {
        if constexpr (LazyFlux) return physical(right, wr);
        else return f_r;
    }

    const double denom = wl.rho * (s_l - wl.u) - wr.rho * (s_r - wr.u);
    if (fabs(denom) < 1.0e-14) {
        if constexpr (LazyFlux) {
            f_l = physical(left, wl);
            f_r = physical(right, wr);
        }
        double alpha;
        if constexpr (PrimitiveReuse) alpha = fmax(fabs(wl.u) + cl, fabs(wr.u) + cr);
        else alpha = fmax(fp_cuda_max_signal_speed_x_2d<RhoReciprocal>(left, gamma),
                          fp_cuda_max_signal_speed_x_2d<RhoReciprocal>(right, gamma));
        return {0.5 * (f_l.rho + f_r.rho) - 0.5 * alpha * (right.rho - left.rho),
                0.5 * (f_l.mom_x + f_r.mom_x) - 0.5 * alpha * (right.mom_x - left.mom_x),
                0.5 * (f_l.mom_y + f_r.mom_y) - 0.5 * alpha * (right.mom_y - left.mom_y),
                0.5 * (f_l.energy + f_r.energy) - 0.5 * alpha * (right.energy - left.energy)};
    }

    const double s_m =
        (wr.p - wl.p + wl.rho * wl.u * (s_l - wl.u) - wr.rho * wr.u * (s_r - wr.u)) / denom;

    if (s_m >= 0.0) {
        if constexpr (LazyFlux) f_l = physical(left, wl);
        const double rho_star = wl.rho * (s_l - wl.u) / (s_l - s_m);
        const double energy_star = rho_star *
            (left.energy / wl.rho + (s_m - wl.u) *
             (s_m + wl.p / (wl.rho * (s_l - wl.u))));
        const fp::Conservative2D u_star{rho_star, rho_star * s_m, rho_star * wl.v, energy_star};
        return {f_l.rho + s_l * (u_star.rho - left.rho),
                f_l.mom_x + s_l * (u_star.mom_x - left.mom_x),
                f_l.mom_y + s_l * (u_star.mom_y - left.mom_y),
                f_l.energy + s_l * (u_star.energy - left.energy)};
    }

    if constexpr (LazyFlux) f_r = physical(right, wr);
    const double rho_star = wr.rho * (s_r - wr.u) / (s_r - s_m);
    const double energy_star = rho_star *
        (right.energy / wr.rho + (s_m - wr.u) *
         (s_m + wr.p / (wr.rho * (s_r - wr.u))));
    const fp::Conservative2D u_star{rho_star, rho_star * s_m, rho_star * wr.v, energy_star};
    return {f_r.rho + s_r * (u_star.rho - right.rho),
            f_r.mom_x + s_r * (u_star.mom_x - right.mom_x),
            f_r.mom_y + s_r * (u_star.mom_y - right.mom_y),
            f_r.energy + s_r * (u_star.energy - right.energy)};
}

template<bool RhoReciprocal = false, bool PrimitiveReuse = false, bool LazyFlux = false>
__device__ fp::Conservative2D fp_cuda_hllc_flux_y_2d(const fp::Conservative2D& bottom,
                                                     const fp::Conservative2D& top,
                                                     double gamma) {
    const fp::Primitive2D wb = fp_cuda_conservative_to_primitive_2d<RhoReciprocal>(bottom, gamma);
    const fp::Primitive2D wt = fp_cuda_conservative_to_primitive_2d<RhoReciprocal>(top, gamma);
    const double cb = fp_cuda_sound_speed_2d(wb, gamma);
    const double ct = fp_cuda_sound_speed_2d(wt, gamma);
    const double s_b = fmin(wb.v - cb, wt.v - ct);
    const double s_t = fmax(wb.v + cb, wt.v + ct);
    const auto physical = [gamma](const fp::Conservative2D& q, const fp::Primitive2D& w) {
        if constexpr (PrimitiveReuse) return fp_cuda_physical_flux_y_from_primitive(q, w);
        else return fp_cuda_physical_flux_y_2d<RhoReciprocal>(q, gamma);
    };
    fp::Conservative2D f_b, f_t;
    if constexpr (!LazyFlux) {
        f_b = physical(bottom, wb);
        f_t = physical(top, wt);
    }

    if (s_b >= 0.0) {
        if constexpr (LazyFlux) return physical(bottom, wb);
        else return f_b;
    }
    if (s_t <= 0.0) {
        if constexpr (LazyFlux) return physical(top, wt);
        else return f_t;
    }

    const double denom = wb.rho * (s_b - wb.v) - wt.rho * (s_t - wt.v);
    if (fabs(denom) < 1.0e-14) {
        if constexpr (LazyFlux) {
            f_b = physical(bottom, wb);
            f_t = physical(top, wt);
        }
        double alpha;
        if constexpr (PrimitiveReuse) alpha = fmax(fabs(wb.v) + cb, fabs(wt.v) + ct);
        else alpha = fmax(fp_cuda_max_signal_speed_y_2d<RhoReciprocal>(bottom, gamma),
                          fp_cuda_max_signal_speed_y_2d<RhoReciprocal>(top, gamma));
        return {0.5 * (f_b.rho + f_t.rho) - 0.5 * alpha * (top.rho - bottom.rho),
                0.5 * (f_b.mom_x + f_t.mom_x) - 0.5 * alpha * (top.mom_x - bottom.mom_x),
                0.5 * (f_b.mom_y + f_t.mom_y) - 0.5 * alpha * (top.mom_y - bottom.mom_y),
                0.5 * (f_b.energy + f_t.energy) - 0.5 * alpha * (top.energy - bottom.energy)};
    }

    const double s_m =
        (wt.p - wb.p + wb.rho * wb.v * (s_b - wb.v) - wt.rho * wt.v * (s_t - wt.v)) / denom;

    if (s_m >= 0.0) {
        if constexpr (LazyFlux) f_b = physical(bottom, wb);
        const double rho_star = wb.rho * (s_b - wb.v) / (s_b - s_m);
        const double energy_star = rho_star *
            (bottom.energy / wb.rho + (s_m - wb.v) *
             (s_m + wb.p / (wb.rho * (s_b - wb.v))));
        const fp::Conservative2D u_star{rho_star, rho_star * wb.u, rho_star * s_m, energy_star};
        return {f_b.rho + s_b * (u_star.rho - bottom.rho),
                f_b.mom_x + s_b * (u_star.mom_x - bottom.mom_x),
                f_b.mom_y + s_b * (u_star.mom_y - bottom.mom_y),
                f_b.energy + s_b * (u_star.energy - bottom.energy)};
    }

    if constexpr (LazyFlux) f_t = physical(top, wt);
    const double rho_star = wt.rho * (s_t - wt.v) / (s_t - s_m);
    const double energy_star = rho_star *
        (top.energy / wt.rho + (s_m - wt.v) *
         (s_m + wt.p / (wt.rho * (s_t - wt.v))));
    const fp::Conservative2D u_star{rho_star, rho_star * wt.u, rho_star * s_m, energy_star};
    return {f_t.rho + s_t * (u_star.rho - top.rho),
            f_t.mom_x + s_t * (u_star.mom_x - top.mom_x),
            f_t.mom_y + s_t * (u_star.mom_y - top.mom_y),
            f_t.energy + s_t * (u_star.energy - top.energy)};
}

template<int Global = 0>
__device__ fp::Conservative2D fp_cuda_sample_cell_2d(const fp::Conservative2D* cells,
                                                     int nx,
                                                     int ny,
                                                     int i,
                                                     int j,
                                                     int periodic_boundary) {
    if (periodic_boundary != 0) {
        while (i < 0) i += nx;
        while (i >= nx) i -= nx;
        while (j < 0) j += ny;
        while (j >= ny) j -= ny;
    } else {
        if (i < 0) i = 0;
        if (i >= nx) i = nx - 1;
        if (j < 0) j = 0;
        if (j >= ny) j = ny - 1;
    }

    return fp::fixed_load<Global>(cells, static_cast<size_t>(j)*nx + i, static_cast<size_t>(nx)*ny);
}

__device__ bool fp_cuda_is_admissible_2d(const fp::Conservative2D& state, double gamma) {
    if (!(state.rho > 0.0) || !isfinite(state.rho) || !isfinite(state.mom_x) ||
        !isfinite(state.mom_y) || !isfinite(state.energy)) {
        return false;
    }
    const double kinetic =
        0.5 * (state.mom_x * state.mom_x + state.mom_y * state.mom_y) / state.rho;
    return (gamma - 1.0) * (state.energy - kinetic) > 0.0;
}

}  // namespace
