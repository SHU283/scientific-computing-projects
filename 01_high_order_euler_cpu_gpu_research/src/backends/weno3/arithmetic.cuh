#pragma once

#include "spatial.cuh"

// Masks are part of the benchmark ABI. Only the host dispatches them.
namespace opt {
using Q = fp::Conservative2D;
namespace math_detail {

constexpr int face_bit = 1, weno_recip = 2, reuse_bit = 4, rho_recip = 8,
              lazy_bit = 16, direction_bit = 32;

__device__ __forceinline__ double sq(double x) { return x * x; }
__device__ __forceinline__ double z_factor(double beta, double tau) {
    const double r = tau / (kWenoEps + beta);
    return 1.0 + r * r;
}

// Right=true means the right-hand state of a FACE (the cell to its right).
template<int A, bool Right>
__device__ __forceinline__ double blend(double p0, double p1, double z0, double z1) {
    constexpr double d0 = Right ? 2.0 / 3.0 : 1.0 / 3.0;
    constexpr double d1 = Right ? 1.0 / 3.0 : 2.0 / 3.0;
    double a = d0 * z0, b = d1 * z1;
    const double sum = a + b;
    if constexpr (A & weno_recip) {
        const double inv = 1.0 / sum;
        a *= inv;
        b *= inv;
    } else {
        a /= sum;
        b /= sum;
    }
    a = fp_cuda_mapped_weight(a, d0);
    b = fp_cuda_mapped_weight(b, d1);
    return (a * p0 + b * p1) / (a + b);
}

template<int A, bool Right>
__device__ __forceinline__ double one(double m, double u, double p) {
    const double b0 = sq(u - m), b1 = sq(p - u), tau = fabs(b0 - b1);
    return blend<A, Right>(Right ? 0.5*m + 0.5*u : -0.5*m + 1.5*u,
                           Right ? 1.5*u - 0.5*p : 0.5*u + 0.5*p,
                           z_factor(b0, tau), z_factor(b1, tau));
}

struct SharedPair { double beta, mid; };

template<int A>
__device__ __forceinline__ double left_from(double m, double u, double p, SharedPair& shared) {
    const double p0 = -0.5*m + 1.5*u, p1 = 0.5*u + 0.5*p;
    const double a = sq(u-m), b = sq(p-u), tau = fabs(a-b);
    shared = {b, p1};
    return blend<A, false>(p0, p1, z_factor(a, tau), z_factor(b, tau));
}

template<int A>
__device__ __forceinline__ double right_from(double p, double pp, SharedPair shared) {
    const double p1 = 1.5*p - 0.5*pp;
    const double c = sq(pp-p), tau = fabs(shared.beta-c);
    return blend<A, true>(shared.mid, p1, z_factor(shared.beta, tau), z_factor(c, tau));
}

template<int A>
__device__ __forceinline__ void cell_component(double m, double u, double p,
                                                double& to_left, double& to_right) {
    const double a = sq(u - m), b = sq(p - u), tau = fabs(a - b);
    const double z0 = z_factor(a, tau), z1 = z_factor(b, tau);
    to_left  = blend<A, true>(0.5*m + 0.5*u, 1.5*u - 0.5*p, z0, z1);
    to_right = blend<A, false>(-0.5*m + 1.5*u, 0.5*u + 0.5*p, z0, z1);
}

} // namespace math_detail

template<int A>
__device__ __forceinline__ void face_pair(Q m, Q u, Q p, Q pp, Q& l, Q& r) {
    if constexpr (!(A & 3)) {
        l = weno3_left_state(m, u, p);
        r = weno3_right_state(u, p, pp);
    } else if constexpr (A & math_detail::face_bit) {
        using namespace math_detail;
        SharedPair a, b, c, d;
        l = {left_from<A>(m.rho, u.rho, p.rho, a), left_from<A>(m.mom_x, u.mom_x, p.mom_x, b),
             left_from<A>(m.mom_y, u.mom_y, p.mom_y, c), left_from<A>(m.energy, u.energy, p.energy, d)};
        r = {right_from<A>(p.rho, pp.rho, a), right_from<A>(p.mom_x, pp.mom_x, b),
             right_from<A>(p.mom_y, pp.mom_y, c), right_from<A>(p.energy, pp.energy, d)};
    } else {
        using namespace math_detail;
        l = {one<A,false>(m.rho, u.rho, p.rho), one<A,false>(m.mom_x, u.mom_x, p.mom_x),
             one<A,false>(m.mom_y, u.mom_y, p.mom_y), one<A,false>(m.energy, u.energy, p.energy)};
        r = {one<A,true>(u.rho, p.rho, pp.rho), one<A,true>(u.mom_x, p.mom_x, pp.mom_x),
             one<A,true>(u.mom_y, p.mom_y, pp.mom_y), one<A,true>(u.energy, p.energy, pp.energy)};
    }
}

// The central cell is the RIGHT state on its left face and vice versa.
template<int A>
__device__ __forceinline__ void cell_pair(Q m, Q u, Q p, Q& l, Q& r) {
    math_detail::cell_component<A>(m.rho, u.rho, p.rho, l.rho, r.rho);
    math_detail::cell_component<A>(m.mom_x, u.mom_x, p.mom_x, l.mom_x, r.mom_x);
    math_detail::cell_component<A>(m.mom_y, u.mom_y, p.mom_y, l.mom_y, r.mom_y);
    math_detail::cell_component<A>(m.energy, u.energy, p.energy, l.energy, r.energy);
}

namespace math_detail {
using W = fp::Primitive2D;

template<int A>
__device__ __forceinline__ W primitive(Q q, double gamma) {
    if constexpr (!(A & rho_recip)) return fp_cuda_conservative_to_primitive_2d(q, gamma);
    const double rho = fmax(q.rho, kMinPositive), inv_rho = 1.0 / rho;
    const double u = q.mom_x * inv_rho, v = q.mom_y * inv_rho;
    const double kinetic = 0.5 * rho * (u*u + v*v);
    return {rho, u, v, fmax((gamma - 1.0) * (q.energy - kinetic), kMinPositive)};
}

// For the direction experiment, express all vector construction in normal
// and tangential coordinates. The primitive conversion stays in x/y order.
template<bool X>
__device__ __forceinline__ Q oriented(double rho, double normal, double tangent, double energy) {
    if constexpr (X) return {rho, normal, tangent, energy};
    else return {rho, tangent, normal, energy};
}

template<int A, bool X>
__device__ __forceinline__ Q physical(Q q, W state, double gamma) {
    const W w = (A & reuse_bit) ? state : primitive<A>(q, gamma);
    if constexpr (A & direction_bit) {
        const double m = X ? q.mom_x : q.mom_y;
        const double t = X ? q.mom_y : q.mom_x;
        const double v = X ? w.u : w.v;
        return oriented<X>(m, m * v + w.p, __dmul_rn(t, v), __dmul_rn(q.energy + w.p, v));
    } else if constexpr (X) {
        return {q.mom_x, q.mom_x * w.u + w.p, __dmul_rn(q.mom_y, w.u), __dmul_rn(q.energy + w.p, w.u)};
    } else {
        return {q.mom_y, __dmul_rn(q.mom_x, w.v), q.mom_y * w.v + w.p, __dmul_rn(q.energy + w.p, w.v)};
    }
}

template<int A, bool X>
__device__ __forceinline__ Q star(Q q, W w, Q f, double s, double contact) {
    const double n = X ? w.u : w.v;
    const double rho = w.rho * (s - n) / (s - contact);
    const double e = rho * (q.energy / w.rho + (contact - n) *
                             (contact + w.p / (w.rho * (s - n))));
    Q u;
    if constexpr (A & direction_bit)
        u = oriented<X>(rho, rho * contact, rho * (X ? w.v : w.u), e);
    else if constexpr (X) u = {rho, rho * contact, rho * w.v, e};
    else u = {rho, rho * w.u, rho * contact, e};
    return {f.rho + s * (u.rho - q.rho), f.mom_x + s * (u.mom_x - q.mom_x),
            f.mom_y + s * (u.mom_y - q.mom_y), f.energy + s * (u.energy - q.energy)};
}

template<int A, bool X>
__device__ __forceinline__ Q hllc(Q l, Q r, double gamma) {
    const W wl = primitive<A>(l, gamma), wr = primitive<A>(r, gamma);
    const double cl = fp_cuda_sound_speed_2d(wl, gamma), cr = fp_cuda_sound_speed_2d(wr, gamma);
    const double vl = X ? wl.u : wl.v, vr = X ? wr.u : wr.v;
    const double sl = fmin(vl - cl, vr - cr), sr = fmax(vl + cl, vr + cr);
    constexpr bool lazy = A & lazy_bit;
    Q fl, fr;
    if constexpr (!lazy) {
        fl = physical<A, X>(l, wl, gamma);
        fr = physical<A, X>(r, wr, gamma);
    }
    if (sl >= 0.0) return lazy ? physical<A, X>(l, wl, gamma) : fl;
    if (sr <= 0.0) return lazy ? physical<A, X>(r, wr, gamma) : fr;

    const double denom = wl.rho * (sl - vl) - wr.rho * (sr - vr);
    if (fabs(denom) < 1.e-14) {
        if constexpr (lazy) {
            fl = physical<A, X>(l, wl, gamma);
            fr = physical<A, X>(r, wr, gamma);
        }
        const double alpha = fmax(fabs(vl) + cl, fabs(vr) + cr);
        return {0.5 * (fl.rho + fr.rho) - 0.5 * alpha * (r.rho - l.rho),
                0.5 * (fl.mom_x + fr.mom_x) - 0.5 * alpha * (r.mom_x - l.mom_x),
                0.5 * (fl.mom_y + fr.mom_y) - 0.5 * alpha * (r.mom_y - l.mom_y),
                0.5 * (fl.energy + fr.energy) - 0.5 * alpha * (r.energy - l.energy)};
    }
    const double contact =
        (wr.p - wl.p + wl.rho * vl * (sl - vl) - wr.rho * vr * (sr - vr)) / denom;
    if constexpr (lazy) {
        const bool take_l = contact >= 0.0;
        const Q q = take_l ? l : r;
        const W w = take_l ? wl : wr;
        const double speed = take_l ? sl : sr;
        return star<A, X>(q, w, physical<A, X>(q, w, gamma), speed, contact);
    }
    if (contact >= 0.0) {
        return star<A, X>(l, wl, fl, sl, contact);
    }
    return star<A, X>(r, wr, fr, sr, contact);
}
} // namespace math_detail

template<int A, bool X>
__device__ __forceinline__ Q riemann(Q l, Q r, Q lower, Q upper, double gamma) {
    // The unprotected pressure test uses a different expression from the
    // floored primitive conversion. Always test first, then convert the winner.
    if (!fp_cuda_is_admissible_2d(l, gamma)) l = lower;
    if (!fp_cuda_is_admissible_2d(r, gamma)) r = upper;
    if constexpr (A & 60) return math_detail::hllc<A & 60, X>(l, r, gamma);
    else if constexpr (X) return fp_cuda_hllc_flux_x_2d(l, r, gamma);
    else return fp_cuda_hllc_flux_y_2d(l, r, gamma);
}

template<int A, bool X>
__device__ __forceinline__ Q flux(Q m, Q u, Q p, Q pp, double gamma) {
    Q l, r;
    face_pair<A & 3>(m, u, p, pp, l, r);
    return riemann<A, X>(l, r, u, p, gamma);
}

} // namespace opt
