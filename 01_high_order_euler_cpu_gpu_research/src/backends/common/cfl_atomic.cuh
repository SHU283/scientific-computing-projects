#pragma once
#include "weno_cfl.cuh"

namespace fp {

// All outputs start at +0. For positive FP64 values (including +Inf),
// unsigned bit order is numerical order. Ignore NaNs, negatives and both zeros.
template<bool NativeMax>
__device__ __forceinline__ void cfl_atomic_update(CflWord* address, double value) {
    if constexpr (NativeMax) {
        if (value > 0.0)
            atomicMax(address, static_cast<CflWord>(__double_as_longlong(value)));
    } else {
        CflWord old = *address;
        while (__longlong_as_double(old) < value) {
            const CflWord assumed = old;
            old = atomicCAS(address, assumed, __double_as_longlong(value));
            if (old == assumed) break;
        }
    }
}

}  // namespace fp
