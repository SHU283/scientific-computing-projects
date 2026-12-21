#pragma once

#include "weno_cfl.cuh"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace fp {

// Opt-in diagnostics: events are reused, rows stay in RAM until the solve ends.
// No event synchronization is inserted between the two reduction stages.
class CflDiagnostics {
    struct Row {
        int step;
        double time, mx, my, dt, stage1_ms, stage2_ms, chain_ms, step_ms;
    };
    const char* path_ = std::getenv("FP_CUDA_CFL_TRACE");
    bool timing_ = false;
    CflEvents events_{};
    std::vector<Row> rows_;
    std::chrono::steady_clock::time_point start_;

    static void check(cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
public:
    CflDiagnostics() {
        const char* setting = std::getenv("FP_CUDA_CFL_PROFILE");
        timing_ = setting && std::string(setting) == "1";
        if (timing_ && (!path_ || !*path_))
            throw std::runtime_error("FP_CUDA_CFL_PROFILE=1 requires FP_CUDA_CFL_TRACE");
        if (timing_) {
            try {
                check(cudaEventCreate(&events_.chain_start));
                check(cudaEventCreate(&events_.stage1_start));
                check(cudaEventCreate(&events_.stage1_end));
                check(cudaEventCreate(&events_.chain_end));
            } catch (...) { destroy(); throw; }
        }
    }
    CflDiagnostics(const CflDiagnostics&) = delete;
    CflDiagnostics& operator=(const CflDiagnostics&) = delete;
    void destroy() noexcept {
        for (auto e : {events_.chain_start, events_.stage1_start,
                       events_.stage1_end, events_.chain_end})
            if (e) cudaEventDestroy(e);
    }
    ~CflDiagnostics() { destroy(); }
    CflEvents* begin() {
        if (timing_) start_ = std::chrono::steady_clock::now();
        return timing_ ? &events_ : nullptr;
    }
    void end(int step, double time, double mx, double my, double dt, bool two_stage) {
        if (!path_ || !*path_) return;
        Row r{step, time, mx, my, dt, 0, 0, 0, 0};
        if (timing_) {
            // The solver's existing step completion has already waited for GPU work.
            r.step_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start_).count();
            float ms;
            check(cudaEventElapsedTime(&ms, events_.stage1_start, events_.stage1_end));
            r.stage1_ms = ms;
            if (two_stage) {
                check(cudaEventElapsedTime(&ms, events_.stage1_end, events_.chain_end));
                r.stage2_ms = ms;
            }
            check(cudaEventElapsedTime(&ms, events_.chain_start, events_.chain_end));
            r.chain_ms = ms;
        }
        rows_.push_back(r);
    }
    void write() const {
        if (!path_ || !*path_) return;
        std::ofstream out(path_);
        if (!out) throw std::runtime_error("Cannot open FP_CUDA_CFL_TRACE");
        out << "step,time,mx,my,dt,stage1_ms,stage2_ms,chain_ms,step_ms\n"
            << std::setprecision(17);
        for (const auto& r : rows_)
            out << r.step << ',' << r.time << ',' << r.mx << ',' << r.my << ',' << r.dt
                << ',' << r.stage1_ms << ',' << r.stage2_ms << ',' << r.chain_ms
                << ',' << r.step_ms << '\n';
        if (!out) throw std::runtime_error("Failed writing FP_CUDA_CFL_TRACE");
    }
};

} // namespace fp
