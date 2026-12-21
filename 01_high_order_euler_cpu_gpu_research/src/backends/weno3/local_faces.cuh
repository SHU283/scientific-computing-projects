#pragma once

// Included after fixed_face_flux in tiling.cuh. Each variant retains the
// original owner for every face, including the second pass of a partial tile.
template<int Policy, int BX>
__device__ __forceinline__ int local_face_index(int index, const volatile int* slot) {
    if constexpr (Policy == 1 || Policy == 7) {
        return *slot;
    } else if constexpr (Policy == 2) {
        // Force fresh reads before and after the flux calculation. Plain
        // threadIdx expressions can be commoned across this entire region.
        unsigned tx, ty;
        asm volatile("mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%tid.y;"
                     : "=r"(tx), "=r"(ty));
        return index + int(ty)*BX + int(tx);
    } else {
        return index;
    }
}

template<bool X, int Policy, int Mask, int BX, int F, int Pitch, class State, class Faces>
__device__ __forceinline__ void local_one_face(const State& states, Faces& out, int index,
                                               const volatile int* slot, int width, int height,
                                               double gamma) {
    constexpr int columns = X ? BX+1 : BX;
    constexpr int interior = kWenoHalo*Pitch + kWenoHalo;
    const int f = local_face_index<Policy,BX>(index,slot);
    const int i = f % columns, j = f / columns;
    if (X ? (i <= width && j < height) : (i < width && j <= height)) {
        const int cell = interior + j*Pitch + i - (X ? 1 : Pitch);
        constexpr int weight = Policy == 7 ? 3 : 1;
        const auto flux = fixed_face_flux<X,Mask,Pitch,false,weight>(states,cell,gamma);
        const int dst = local_face_index<Policy,BX>(index,slot);
        out.put(dst + (dst/columns)*F, pack_tile_state(flux));
    }
}

template<int Policy, int Mask, int BX, int BY, int F, int Pitch, class State, class FX, class FY>
__device__ __forceinline__ void local_face_loop(const State& states, FX& fx, FY& fy,
                                              int width, int height, double gamma) {
    static_assert(((Policy >= 1 && Policy <= 3) || Policy == 7) && BX*BY == 256 && !(Mask & FaceReuse));
    constexpr int threads = BX*BY, nx = (BX+1)*BY, ny = BX*(BY+1);
    constexpr int faces = nx > ny ? nx : ny;
    const int lane = int(threadIdx.y)*BX + int(threadIdx.x);
    if constexpr (Policy == 1 || Policy == 7) {
        // Three planes of 256 32-bit words. Consecutive lanes use consecutive
        // banks. Each thread reads only its own slots, so no barrier is needed.
        __shared__ volatile int saved[3][threads];
        saved[1][lane] = width;
        saved[2][lane] = height;
        volatile int* const slot = &saved[0][lane];
        for (*slot = lane; *slot < faces; *slot += threads) {
            local_one_face<true,Policy,Mask,BX,F,Pitch>(
                states,fx,0,slot,saved[1][lane],saved[2][lane],gamma);
            local_one_face<false,Policy,Mask,BX,F,Pitch>(
                states,fy,0,slot,saved[1][lane],saved[2][lane],gamma);
        }
    } else if constexpr (Policy == 2) {
        // Keep only a uniform pass offset live between both directions.
        #pragma unroll 1
        for (int base = 0; base < faces; base += threads) {
            if (local_face_index<Policy,BX>(base,nullptr) >= faces) break;
            local_one_face<true,Policy,Mask,BX,F,Pitch>(states,fx,base,nullptr,width,height,gamma);
            local_one_face<false,Policy,Mask,BX,F,Pitch>(states,fy,base,nullptr,width,height,gamma);
        }
    } else {
        // Independent induction variables expire at the end of each axis.
        for (int f = lane; f < nx; f += threads)
            local_one_face<true,Policy,Mask,BX,F,Pitch>(states,fx,f,nullptr,width,height,gamma);
        for (int f = lane; f < ny; f += threads)
            local_one_face<false,Policy,Mask,BX,F,Pitch>(states,fy,f,nullptr,width,height,gamma);
    }
}
