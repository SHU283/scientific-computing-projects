#include "weno_cfl.cuh"
#include "cfl_atomic.cuh"
#include "cfl_reduction.cuh"
#include "euler_2d.cuh"
#include "fixed_field.cuh"
#include <algorithm>
#include <cerrno>
#include <climits>

namespace {

using fp::CflWord;
using fp::CflMode;

template<bool NativeMax>
__device__ __forceinline__ void submit(CflWord* x, CflWord* y, double2 speed) {
    fp::cfl_atomic_update<NativeMax>(x, speed.x);
    fp::cfl_atomic_update<NativeMax>(y, speed.y);
}

template<bool NativeMax>
__global__ void fp_cuda_max_signal_speed_2d_kernel(const fp::Conservative2D* cells,
                                                   int n,
                                                   double gamma,
                                                   CflWord* max_x,
                                                   CflWord* max_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    fp::cfl_atomic_update<NativeMax>(
        max_x, fp_cuda_max_signal_speed_x_2d(cells[idx], gamma));
    fp::cfl_atomic_update<NativeMax>(
        max_y, fp_cuda_max_signal_speed_y_2d(cells[idx], gamma));
}

// All lanes participate, including the tail of a non-multiple-of-256 grid.
template<bool NativeMax>
__global__ void fp_cuda_block_signal_speed_2d_kernel(const fp::Conservative2D* cells,
        int count, double gamma, CflWord* max_x, CflWord* max_y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double2 speed = make_double2(0., 0.);
    if (i < count) {
        const auto w = fp_cuda_conservative_to_primitive_2d(cells[i], gamma);
        const double c = fp_cuda_sound_speed_2d(w, gamma);
        speed = make_double2(fabs(w.u) + c, fabs(w.v) + c);
    }
    const double2 maximum = block_max_speed(speed);
    if (threadIdx.x == 0) {
        fp::cfl_atomic_update<NativeMax>(max_x, maximum.x);
        fp::cfl_atomic_update<NativeMax>(max_y, maximum.y);
    }
}

// Same primitive conversion, pressure/density floors and FP64 formula as V1.
// AtomicCAS ignores NaN candidates. fmax(0, speed) preserves that behavior per
// direction, including all-NaN blocks, while positive infinity still wins.
__device__ __forceinline__ double2 cfl_speed(const fp::Conservative2D& cell, double gamma) {
    const auto w = fp_cuda_conservative_to_primitive_2d(cell, gamma);
    const double c = fp_cuda_sound_speed_2d(w, gamma);
    return make_double2(fmax(0., fabs(w.u) + c), fmax(0., fabs(w.v) + c));
}

template<int Threads, CflMode Mode, bool NativeMax, int Global>
__device__ __forceinline__ void cfl_stage1_body(const fp::Conservative2D* cells, int count, double gamma,
                                                CflWord* max_x, CflWord* max_y, double2* block_max) {
    constexpr bool Stride = Mode == CflMode::stride_thread_atomic ||
                            Mode == CflMode::stride_warp_atomic ||
                            Mode == CflMode::stride_atomic || Mode == CflMode::stride_two_stage;
    double2 local = make_double2(0., 0.);
    // size_t avoids overflow of the stride or final increment near INT_MAX.
    const size_t tid = size_t(blockIdx.x) * Threads + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * Threads;
    for (size_t i = tid; i < size_t(count); i += stride) {
        const double2 speed = cfl_speed(fp::fixed_load<Global>(cells, i, size_t(count)), gamma);
        local = DirectionalMax{}(local, speed);
        if constexpr (!Stride) break;
    }
    if constexpr (Mode == CflMode::stride_thread_atomic) {
        // V7: only threads with at least one input publish their register pair.
        if (tid < size_t(count)) submit<NativeMax>(max_x, max_y, local);
    } else if constexpr (Mode == CflMode::stride_warp_atomic) {
        // V8: all lanes, including the tail, participate in the same shuffle.
        const double2 maximum = warp_max_speed<32>(local, 0xffffffffu);
        if ((threadIdx.x & 31) == 0 && tid < size_t(count))
            submit<NativeMax>(max_x, max_y, maximum);
    } else {
        constexpr bool Cub = Mode == CflMode::cub_atomic || Mode == CflMode::cub_two_stage;
        constexpr bool TwoStage = Mode == CflMode::shuffle_two_stage ||
                                  Mode == CflMode::stride_two_stage || Mode == CflMode::cub_two_stage;
        double2 maximum;
        if constexpr (Cub) maximum = cub_block_max_speed<Threads>(local);
        else maximum = shuffle_block_max_speed<Threads>(local);
        if (threadIdx.x == 0) {
            if constexpr (TwoStage) block_max[blockIdx.x] = maximum;
            else submit<NativeMax>(max_x, max_y, maximum);
        }
    }
}

// Preserve the AoS kernel signature used by the existing CFL SASS audits.
template<int Threads, CflMode Mode, bool NativeMax>
__global__ void cfl_stage1(const fp::Conservative2D* cells, int count, double gamma,
                          CflWord* max_x, CflWord* max_y, double2* block_max) {
    cfl_stage1_body<Threads, Mode, NativeMax, 0>(cells, count, gamma, max_x, max_y, block_max);
}

template<int Threads, CflMode Mode, int Global>
__global__ void cfl_stage1_fixed(const fp::Conservative2D* cells, int count, double gamma,
                                CflWord* max_x, CflWord* max_y) {
    static_assert(Global >= 1 && Global <= 4);
    cfl_stage1_body<Threads, Mode, true, Global>(cells, count, gamma, max_x, max_y, nullptr);
}

// The mode, thread count and atomic strategy have been checked before any stream work.
template<int Global>
void launch_fixed_stage1(const fp::CflConfig& c, const fp::Conservative2D* cells, int count,
                         double gamma, CflWord* x, CflWord* y, cudaStream_t stream) {
    if (c.mode == CflMode::shuffle_atomic)
        cfl_stage1_fixed<256, CflMode::shuffle_atomic, Global><<<c.blocks, 256, 0, stream>>>(
            cells, count, gamma, x, y);
    else
        cfl_stage1_fixed<512, CflMode::stride_atomic, Global><<<c.blocks, 512, 0, stream>>>(
            cells, count, gamma, x, y);
}

__global__ void cfl_stage2(const double2* block_max, int count,
                          CflWord* max_x, CflWord* max_y) {
    double2 local = make_double2(0., 0.);
    for (size_t i = threadIdx.x; i < size_t(count); i += 256)
        local = DirectionalMax{}(local, block_max[i]);
    const double2 maximum = shuffle_block_max_speed<256>(local);
    if (threadIdx.x == 0) {
        *max_x = __double_as_longlong(maximum.x);
        *max_y = __double_as_longlong(maximum.y);
    }
}

void cfl_check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("CFL: ") + cudaGetErrorString(error));
}

int positive_setting(const char* name, int fallback) {
    const char* text = std::getenv(name);
    if (!text) return fallback;
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno || end == text || *end || value <= 0 || value > INT_MAX)
        throw std::runtime_error(std::string(name) + " expects a positive integer");
    return static_cast<int>(value);
}

template<int Threads, bool NativeMax>
void launch_stage1(const fp::CflConfig& c, const fp::Conservative2D* cells,
                   int count, double gamma, CflWord* x, CflWord* y,
                   double2* partial, cudaStream_t stream) {
    // Select once per launch on the host. No device-side strategy branch.
    const auto launch = [&](auto kernel) {
        kernel<<<c.blocks, Threads, 0, stream>>>(cells, count, gamma, x, y, partial);
    };
    switch (c.mode) {
    case CflMode::atomic:
        fp_cuda_max_signal_speed_2d_kernel<NativeMax><<<c.blocks, Threads, 0, stream>>>(
            cells, count, gamma, x, y);
        break;
    case CflMode::cub_atomic:
        if constexpr (Threads == 256)
            fp_cuda_block_signal_speed_2d_kernel<NativeMax><<<c.blocks, Threads, 0, stream>>>(
                cells, count, gamma, x, y);
        else launch(cfl_stage1<Threads, CflMode::cub_atomic, NativeMax>);
        break;
    case CflMode::shuffle_atomic:
        launch(cfl_stage1<Threads, CflMode::shuffle_atomic, NativeMax>); break;
    case CflMode::shuffle_two_stage:
        launch(cfl_stage1<Threads, CflMode::shuffle_two_stage, false>); break;
    case CflMode::stride_two_stage:
        launch(cfl_stage1<Threads, CflMode::stride_two_stage, false>); break;
    case CflMode::stride_atomic:
        launch(cfl_stage1<Threads, CflMode::stride_atomic, NativeMax>); break;
    case CflMode::cub_two_stage:
        launch(cfl_stage1<Threads, CflMode::cub_two_stage, false>); break;
    case CflMode::stride_thread_atomic:
        launch(cfl_stage1<Threads, CflMode::stride_thread_atomic, NativeMax>); break;
    case CflMode::stride_warp_atomic:
        launch(cfl_stage1<Threads, CflMode::stride_warp_atomic, NativeMax>); break;
    }
}

template<int Threads>
void dispatch(const fp::CflConfig& c, const fp::Conservative2D* cells, int count,
              double gamma, CflWord* x, CflWord* y, double2* partial, cudaStream_t stream) {
    if (c.native_max) launch_stage1<Threads, true>(c, cells, count, gamma, x, y, partial, stream);
    else launch_stage1<Threads, false>(c, cells, count, gamma, x, y, partial, stream);
}

}  // namespace

namespace fp {

const char* cfl_mode_name(CflMode mode) {
    switch (mode) {
    case CflMode::atomic: return "atomic";
    case CflMode::cub_atomic: return "cub_atomic";
    case CflMode::shuffle_atomic: return "shuffle_atomic";
    case CflMode::shuffle_two_stage: return "shuffle_two_stage";
    case CflMode::stride_two_stage: return "stride_two_stage";
    case CflMode::stride_atomic: return "stride_atomic";
    case CflMode::cub_two_stage: return "cub_two_stage";
    case CflMode::stride_thread_atomic: return "stride_thread_atomic";
    case CflMode::stride_warp_atomic: return "stride_warp_atomic";
    }
    throw std::runtime_error("Invalid CFL mode");
}

CflConfig weno_cfl_config(int count) {
    if (count <= 0) throw std::runtime_error("CFL requires a positive cell count");
    CflConfig c;
    const char* setting = std::getenv("FP_CUDA_CFL_MODE");
    if (!setting) c.mode = use_block_cfl() ? CflMode::cub_atomic : CflMode::atomic;
    else {
        bool found = false;
        for (auto m : {CflMode::atomic, CflMode::cub_atomic, CflMode::shuffle_atomic,
                       CflMode::shuffle_two_stage, CflMode::stride_two_stage,
                       CflMode::stride_atomic, CflMode::cub_two_stage,
                       CflMode::stride_thread_atomic, CflMode::stride_warp_atomic})
            if (std::string(setting) == cfl_mode_name(m)) { c.mode = m; found = true; }
        if (!found) throw std::runtime_error("Unknown FP_CUDA_CFL_MODE");
    }
    if (const char* op = std::getenv("FP_CUDA_CFL_ATOMIC")) {
        if (std::string(op) == "max") c.native_max = true;
        else if (std::string(op) != "cas")
            throw std::runtime_error("FP_CUDA_CFL_ATOMIC expects cas or max");
        if (c.native_max && c.two_stage())
            throw std::runtime_error("FP_CUDA_CFL_ATOMIC=max requires an atomic mode");
    }
    c.threads = positive_setting("FP_CUDA_CFL_THREADS", 256);
    if (c.threads != 128 && c.threads != 256 && c.threads != 512)
        throw std::runtime_error("FP_CUDA_CFL_THREADS expects 128, 256 or 512");
    int device;
    cfl_check(cudaGetDevice(&device));
    cfl_check(cudaDeviceGetAttribute(&c.sm_count, cudaDevAttrMultiProcessorCount, device));
    const int full = 1 + (count - 1) / c.threads;
    const bool stride = c.strided();
    c.blocks = stride ? std::min(full, positive_setting("FP_CUDA_CFL_BLOCKS", 4 * c.sm_count)) : full;
    if (!stride && std::getenv("FP_CUDA_CFL_BLOCKS"))
        throw std::runtime_error("FP_CUDA_CFL_BLOCKS is only valid for stride modes");
    return c;
}

void launch_weno_cfl(const CflConfig& c, const Conservative2D* cells, int count,
                     double gamma, CflWord* x, CflWord* y, double2* partial,
                     cudaStream_t stream, const CflEvents* events, int global_layout,
                     bool paired_words) {
    if (paired_words && (!x || y != x + 1))
        throw std::runtime_error("Paired CFL outputs must be consecutive");
    if (count <= 0 || c.blocks <= 0 || (c.threads != 128 && c.threads != 256 && c.threads != 512))
        throw std::runtime_error("Invalid CFL launch dimensions");
    if (global_layout != 0) {
        if (global_layout < 1 || global_layout > 4)
            throw std::runtime_error("Unknown CFL global layout");
        if (!c.native_max || !((c.mode == CflMode::shuffle_atomic && c.threads == 256) ||
                               (c.mode == CflMode::stride_atomic && c.threads == 512)))
            throw std::runtime_error("SoA/AoSoA CFL requires V2/256 MAX or V5/512 MAX");
    }
    const bool stride = c.strided();
    if (!stride && c.blocks != 1 + (count - 1) / c.threads)
        throw std::runtime_error("Non-stride CFL requires the full grid");
    if (c.two_stage() && !partial) throw std::runtime_error("CFL partial buffer is missing");
    if (events) cfl_check(cudaEventRecord(events->chain_start, stream));
    if (!c.two_stage()) {
        cfl_check(cudaMemsetAsync(x, 0, (paired_words ? 2 : 1) * sizeof(CflWord), stream));
        if (!paired_words) cfl_check(cudaMemsetAsync(y, 0, sizeof(CflWord), stream));
    }
    if (events) cfl_check(cudaEventRecord(events->stage1_start, stream));
    if (global_layout == 1) launch_fixed_stage1<1>(c, cells, count, gamma, x, y, stream);
    else if (global_layout == 2) launch_fixed_stage1<2>(c, cells, count, gamma, x, y, stream);
    else if (global_layout == 3) launch_fixed_stage1<3>(c, cells, count, gamma, x, y, stream);
    else if (global_layout == 4) launch_fixed_stage1<4>(c, cells, count, gamma, x, y, stream);
    else if (c.threads == 128) dispatch<128>(c, cells, count, gamma, x, y, partial, stream);
    else if (c.threads == 512) dispatch<512>(c, cells, count, gamma, x, y, partial, stream);
    else dispatch<256>(c, cells, count, gamma, x, y, partial, stream);
    cfl_check(cudaGetLastError());
    if (events) cfl_check(cudaEventRecord(events->stage1_end, stream));
    if (c.two_stage()) {
        cfl_stage2<<<1, 256, 0, stream>>>(partial, c.blocks, x, y);
        cfl_check(cudaGetLastError());
    }
    if (events) cfl_check(cudaEventRecord(events->chain_end, stream));
}

void launch_weno_cfl(bool block_reduce, int blocks, const fp::Conservative2D* cells,
                     int count, double gamma, double* max_x, double* max_y) {
    // Legacy WENO-2 CAS buffers retain their original double storage.
    auto* x = reinterpret_cast<CflWord*>(max_x);
    auto* y = reinterpret_cast<CflWord*>(max_y);
    if (block_reduce)
        fp_cuda_block_signal_speed_2d_kernel<false><<<blocks, kCflBlock>>>(cells, count, gamma, x, y);
    else
        fp_cuda_max_signal_speed_2d_kernel<false><<<blocks, kCflBlock>>>(cells, count, gamma, x, y);
}

}  // namespace fp
