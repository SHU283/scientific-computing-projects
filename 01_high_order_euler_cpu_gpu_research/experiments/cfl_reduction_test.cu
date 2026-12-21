#include "../src/backends/common/weno_cfl.cuh"
#include "../src/backends/common/cfl_atomic.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using fp::CflConfig;
using fp::CflMode;
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Buffers {
    fp::Conservative2D* cells{};
    fp::CflWord *x{}, *y{};
    double2* partial{};
    cudaStream_t stream{};
    Buffers(int n) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMalloc(&cells, size_t(n) * sizeof(*cells)));
        check(cudaMalloc(&x, sizeof(*x)));
        check(cudaMalloc(&y, sizeof(*y)));
        check(cudaMalloc(&partial, size_t(1 + (n - 1) / 128) * sizeof(double2)));
    }
    ~Buffers() {
        cudaFree(cells); cudaFree(x); cudaFree(y); cudaFree(partial); cudaStreamDestroy(stream);
    }
    double2 run(CflConfig c, int n, const fp::CflEvents* events = nullptr) {
        fp::launch_weno_cfl(c, cells, n, 1.4, x, y, partial, stream, events);
        fp::CflWord a, b;
        check(cudaMemcpyAsync(&a, x, sizeof(a), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(&b, y, sizeof(b), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return make_double2(fp::cfl_decode(a), fp::cfl_decode(b));
    }
};

// Exercise exact candidate bit patterns even when fabs/sound speed in a
// physical state would hide -0 or a subnormal before reaching the atomic.
template<bool NativeMax>
__global__ void check_candidate(fp::CflWord* x, fp::CflWord bits) {
    fp::cfl_atomic_update<NativeMax>(x, __longlong_as_double(bits));
}

void check_bits(Buffers& b) {
    for (auto bits : {0ull, 0x8000000000000000ull, 0x7ff8000000000001ull,
                      0xfff8000000000001ull, 0x7ff0000000000001ull, 0xfff0000000000000ull,
                      1ull, 0x3ff0000000000001ull, 0x7fefffffffffffffull, 0x7ff0000000000000ull}) {
        check(cudaMemsetAsync(b.x, 0, sizeof(*b.x), b.stream));
        check(cudaMemsetAsync(b.y, 0, sizeof(*b.y), b.stream));
        check_candidate<false><<<1, 1, 0, b.stream>>>(b.x, bits);
        check_candidate<true><<<1, 1, 0, b.stream>>>(b.y, bits);
        fp::CflWord a, c;
        check(cudaMemcpyAsync(&a, b.x, sizeof(a), cudaMemcpyDeviceToHost, b.stream));
        check(cudaMemcpyAsync(&c, b.y, sizeof(c), cudaMemcpyDeviceToHost, b.stream));
        check(cudaStreamSynchronize(b.stream));
        if (a != c || a != (bits <= 0x7ff0000000000000ull ? bits : 0ull))
            throw std::runtime_error("CFL candidate bit pattern mismatch");
    }
    std::cerr << "PASS 10 direct candidate bit patterns (CAS/MAX)\n";
}

std::vector<CflConfig> configs(int n, int sm, bool expanded) {
    std::vector<CflConfig> result;
    for (auto mode : {CflMode::atomic, CflMode::cub_atomic, CflMode::shuffle_atomic,
                     CflMode::shuffle_two_stage, CflMode::stride_two_stage,
                     CflMode::stride_atomic, CflMode::cub_two_stage,
                     CflMode::stride_thread_atomic, CflMode::stride_warp_atomic}) {
        if (!expanded && (mode == CflMode::stride_thread_atomic || mode == CflMode::stride_warp_atomic))
            continue;
        for (int threads : {128, 256, 512}) {
            const int full = 1 + (n - 1) / threads;
            std::vector<int> grids{full};
            if (CflConfig{mode}.strided())
                for (int multiplier : {1, 2, 4, 8, 16}) grids.push_back(std::min(full, sm * multiplier));
            std::sort(grids.begin(), grids.end());
            grids.erase(std::unique(grids.begin(), grids.end()), grids.end());
            for (int blocks : grids) {
                CflConfig c{mode, threads, blocks, sm};
                result.push_back(c);
                if (expanded && !c.two_stage()) {
                    c.native_max = true;
                    result.push_back(c);
                }
            }
        }
    }
    return result;
}

std::vector<fp::Conservative2D> field(int n) {
    std::mt19937 generator(1701);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<fp::Conservative2D> cells(n);
    for (auto& v : cells) {
        const double rho = 0.1 + unit(generator), u = 3 * unit(generator) - 1.5;
        const double vy = 4 * unit(generator) - 2, p = 0.2 + unit(generator);
        v = {rho, rho * u, rho * vy, p / 0.4 + 0.5 * rho * (u*u + vy*vy)};
    }
    // Maxima in different cells catch an accidental max(sx + sy) reduction.
    if (n >= 2) {
        cells[0] = {1, 10, 0, 52.5};
        cells[n - 1] = {1, 0, 20, 202.5};
    }
    return cells;
}

int main(int argc, char** argv) try {
    int device; check(cudaGetDevice(&device));
    cudaDeviceProp props; check(cudaGetDeviceProperties(&props, device));
    std::cerr << "device=" << props.name << " sm=" << props.multiProcessorCount
              << " memory=" << props.totalGlobalMem << '\n';
    if (argc > 1 && std::string(argv[1]) == "--config") {
        const auto c = fp::weno_cfl_config(argc > 2 ? std::stoi(argv[2]) : 360000);
        std::cout << fp::cfl_mode_name(c.mode) << ' ' << c.threads << ' ' << c.blocks << '\n';
        return 0;
    }
    const bool expanded_bench = argc > 1 && std::string(argv[1]) == "--bench-all";
    const bool benchmark = expanded_bench || (argc > 1 && std::string(argv[1]) == "--bench");
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    std::vector<int> counts{1, 7, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512,
                            513, 1023, 65536, 360000, 1048576, 4194304};
    if (quick) counts = {7, 33, 257, 1023};
    if (benchmark) counts = {argc > 2 ? std::stoi(argv[2]) : 360000};
    const int repeats = argc > 3 ? std::stoi(argv[3]) : 10;
    Buffers b(*std::max_element(counts.begin(), counts.end()));
    int tests = 0;
    if (!benchmark) check_bits(b);
    if (benchmark) std::cout << "count,mode,threads,blocks,sample,stage1_ms,stage2_ms,chain_ms"
                             << (expanded_bench ? ",strategy\n" : "\n");
    for (int n : counts) {
        auto host = field(n);
        check(cudaMemcpyAsync(b.cells, host.data(), n * sizeof(host[0]), cudaMemcpyHostToDevice, b.stream));
        const double2 expected = b.run({CflMode::atomic, 256, 1 + (n - 1) / 256}, n);
        auto variants = configs(n, props.multiProcessorCount, !benchmark || expanded_bench);
        if (!benchmark) {
            for (int scenario = 0; scenario < 5; ++scenario) {
                if (scenario == 1) // Small values after a previous large maximum.
                    for (auto& c : host) c = {1, 0, 0, 2.5};
                if (scenario == 2) // NaN x direction must not discard finite y.
                    for (auto& c : host) c = {1, NAN, 2, 2.5};
                if (scenario == 3)
                    for (auto& c : host) c = {1, NAN, NAN, NAN};
                if (scenario == 4) host.back() = {1, INFINITY, 1, INFINITY};
                check(cudaMemcpyAsync(b.cells, host.data(), n * sizeof(host[0]), cudaMemcpyHostToDevice, b.stream));
                auto ref = b.run({CflMode::atomic, 256, 1 + (n - 1) / 256}, n);
                for (auto c : variants) {
                    const double poison = 1.e300;
                    check(cudaMemcpyAsync(b.x, &poison, 8, cudaMemcpyHostToDevice, b.stream));
                    check(cudaMemcpyAsync(b.y, &poison, 8, cudaMemcpyHostToDevice, b.stream));
                    check(cudaMemsetAsync(b.partial, 0xff, c.blocks * sizeof(double2), b.stream));
                    const auto actual = b.run(c, n);
                    if (std::memcmp(&ref, &actual, sizeof(ref)))
                        throw std::runtime_error("Bit mismatch: n=" + std::to_string(n) +
                            " scenario=" + std::to_string(scenario) + " " + fp::cfl_mode_name(c.mode) +
                            (c.native_max ? " max" : " cas/none") + " threads=" + std::to_string(c.threads)
                            + " blocks=" + std::to_string(c.blocks));
                    ++tests;
                }
            }
            std::cerr << "checked count=" << n << '\n';
        } else {
            constexpr int batch = 20;
            std::vector<fp::CflEvents> events(batch);
            for (auto& e : events)
                for (auto p : {&e.chain_start, &e.stage1_start, &e.stage1_end, &e.chain_end})
                    check(cudaEventCreate(p));
            for (auto c : variants)
                for (int warm = 0; warm < 20; ++warm) b.run(c, n);
            std::mt19937 order(42);
            for (int sample = 0; sample < repeats; ++sample) {
                std::shuffle(variants.begin(), variants.end(), order);
                for (auto c : variants) {
                    for (int j = 0; j < batch; ++j)
                        fp::launch_weno_cfl(c, b.cells, n, 1.4, b.x, b.y, b.partial, b.stream, &events[j]);
                    check(cudaStreamSynchronize(b.stream));
                    double s1 = 0, s2 = 0, chain = 0;
                    for (auto e : events) {
                        float t;
                        check(cudaEventElapsedTime(&t, e.stage1_start, e.stage1_end)); s1 += t;
                        if (c.two_stage()) {
                            check(cudaEventElapsedTime(&t, e.stage1_end, e.chain_end)); s2 += t;
                        }
                        check(cudaEventElapsedTime(&t, e.chain_start, e.chain_end)); chain += t;
                    }
                    const auto value = b.run(c, n);
                    if (std::memcmp(&expected, &value, sizeof(value))) throw std::runtime_error("Benchmark mismatch");
                    std::cout << n << ',' << fp::cfl_mode_name(c.mode) << ',' << c.threads << ',' << c.blocks
                              << ',' << sample << ',' << std::setprecision(10) << s1 / batch
                              << ',' << s2 / batch << ',' << chain / batch;
                    if (expanded_bench)
                        std::cout << ',' << (c.two_stage() ? "none" : c.native_max ? "max" : "cas");
                    std::cout << '\n';
                }
            }
            for (auto e : events)
                for (auto p : {e.chain_start, e.stage1_start, e.stage1_end, e.chain_end}) check(cudaEventDestroy(p));
        }
    }
    if (!benchmark) std::cout << "PASS bitwise comparisons=" << tests << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
}
