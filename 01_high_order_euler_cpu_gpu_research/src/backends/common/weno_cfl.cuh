#pragma once

#include "euler2d.h"
#include <cuda_runtime.h>
#include <cstring>

namespace fp {

enum class CflMode { atomic, cub_atomic, shuffle_atomic, shuffle_two_stage,
                     stride_two_stage, stride_atomic, cub_two_stage,
                     stride_thread_atomic, stride_warp_atomic };

using CflWord = unsigned long long;
static_assert(sizeof(CflWord) == sizeof(double));

inline double cfl_decode(CflWord bits) {
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct CflConfig {
    CflMode mode = CflMode::atomic;
    int threads = 256;
    int blocks = 1;
    int sm_count = 0;
    bool native_max = false;
    bool strided() const {
        return mode == CflMode::stride_atomic || mode == CflMode::stride_two_stage ||
               mode == CflMode::stride_thread_atomic || mode == CflMode::stride_warp_atomic;
    }
    bool two_stage() const {
        return mode == CflMode::shuffle_two_stage || mode == CflMode::stride_two_stage ||
               mode == CflMode::cub_two_stage;
    }
};

// Configured once at solver setup. Legacy flag is used only if MODE is absent.
CflConfig weno_cfl_config(int count);
const char* cfl_mode_name(CflMode mode);

struct CflEvents {
    cudaEvent_t chain_start{}, stage1_start{}, stage1_end{}, chain_end{};
};

// Owns no storage. Caller allocates config.blocks double2 values once for two
// stage modes. Resets atomic outputs, but overwrites all two-stage outputs.
// Non-AoS layouts (1 SoA, 2 AoSoA32, 3 AoSoA8, 4 AoSoA16) require
// V2/256 or V5/512 with native MAX.
void launch_weno_cfl(const CflConfig& config, const Conservative2D* cells,
                     int count, double gamma, CflWord* max_x, CflWord* max_y,
                     double2* block_max, cudaStream_t stream = nullptr,
                     const CflEvents* events = nullptr, int global_layout = 0,
                     bool paired_words = false); // max_x owns two adjacent words when true.

// Original WENO-2 interface and V0/V1 implementations remain available.
void launch_weno_cfl(bool block_reduce, int blocks, const fp::Conservative2D* cells,
                     int count, double gamma, double* max_x, double* max_y);

}  // namespace fp
