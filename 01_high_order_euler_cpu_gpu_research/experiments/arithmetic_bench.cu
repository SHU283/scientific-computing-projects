// Isolated, output-consuming WENO and HLLC timings. No solver data or
// allocation is touched between the start and stop events.
#include "../src/backends/weno3/arithmetic.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using opt::Q;
struct Pair { Q l, r; };
struct Input { Q m, u, p, pp; };
constexpr int threads = 128;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<int A, bool Cell>
__global__ void weno(const Input* in, Pair* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto& s = in[i];
    Q l, r;
    if constexpr (Cell) opt::cell_pair<A>(s.m, s.u, s.p, l, r);
    else opt::face_pair<A>(s.m, s.u, s.p, s.pp, l, r);
    out[i] = {l, r};
}

template<int A>
__global__ void hllc(const Input* in, Pair* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto& s = in[i];
    out[i] = {opt::riemann<A, true>(s.u, s.p, s.m, s.pp, 1.4),
              opt::riemann<A, false>(s.u, s.p, s.m, s.pp, 1.4)};
}

__global__ void old_cell(const Input* in, Pair* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto& s = in[i];
    out[i] = {weno3_right_state(s.m, s.u, s.p), weno3_left_state(s.m, s.u, s.p)};
}

using Kernel = void(*)(const Input*, Pair*, int);
Kernel select_weno(int mask, bool cell) {
    if (cell) return mask & 2 ? weno<2, true> : weno<0, true>;
    switch (mask & 3) {
        case 1: return weno<1, false>;
        case 2: return weno<2, false>;
        case 3: return weno<3, false>;
        default: return weno<0, false>;
    }
}

template<int Mask = 60>
Kernel select_hllc(int mask) {
    if (mask == Mask) return hllc<Mask>;
    if constexpr (Mask > 0) return select_hllc<Mask - 4>(mask);
    throw std::runtime_error("Unknown HLLC mask");
}

Q gas(double rho, double u, double v, double p) {
    return {rho, rho*u, rho*v, p/0.4 + 0.5*rho*(u*u + v*v)};
}

std::vector<Input> make_input(int n) {
    std::mt19937 gen(1701);
    std::uniform_real_distribution<double> dist(0., 1.);
    std::vector<Input> field(n);
    for (auto& s : field) {
        for (auto* q : {&s.m, &s.u, &s.p, &s.pp}) {
            const double rho = 0.1 + dist(gen), x = 6*dist(gen)-3;
            const double y = 6*dist(gen)-3, p = 0.2 + dist(gen);
            *q = gas(rho, x, y, p);
        }
    }
    return field;
}

std::vector<Input> branch_tests() {
    const auto lower = gas(1, 0.1, 0.2, 1), upper = gas(2, -0.1, 0.5, 0.1);
    std::vector<Input> f;
    for (double u : {-5., -0.25, 0., 0.25, 5.}) {
        const Q q = gas(1, u, -u, 1);
        f.push_back({lower, q, q, upper});
    }
    for (Q bad : {Q{0.,1.,0.,2.}, Q{-1.,0.,0.,1.}, Q{1.,1.,2.,0.},
                  Q{1.,NAN,0.,1.}, Q{1.,0.,INFINITY,1.}, Q{1.,0.,0.,NAN}}) {
        f.push_back({lower, bad, upper, upper});
        f.push_back({lower, lower, bad, upper});
        f.push_back({lower, bad, bad, upper});
    }
    f.push_back({lower, gas(1.e-16,0.,0.,1.e-16), gas(1.e-15,0.,0.,1.e-14), upper});
    return f;
}

struct Device {
    Input* input = nullptr;
    Pair* output = nullptr;
    cudaEvent_t start{}, stop{};

    ~Device() {
        cudaEventDestroy(start); cudaEventDestroy(stop);
        cudaFree(input); cudaFree(output);
    }
    void init(int n) {
        check(cudaMalloc(&input, sizeof(Input)*n));
        check(cudaMalloc(&output, sizeof(Pair)*n));
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
    }

    void upload(const std::vector<Input>& field) {
        check(cudaMemcpy(input, field.data(), sizeof(Input)*field.size(), cudaMemcpyHostToDevice));
    }

    void launch(Kernel kernel, int n) {
        kernel<<<1 + (n-1)/threads, threads>>>(input, output, n);
        check(cudaGetLastError());
    }

    std::vector<Pair> get(Kernel kernel, int n) {
        std::vector<Pair> out(n);
        launch(kernel, n);
        check(cudaMemcpy(out.data(), output, sizeof(Pair)*n, cudaMemcpyDeviceToHost));
        return out;
    }

    double validate(Kernel original, Kernel candidate, int n, bool reciprocal, const char* label) {
        const auto ref = get(original, n);
        const auto actual = get(candidate, n);
        double max_error = 0., sum = 0.;
        static_assert(sizeof(Pair) == 8*sizeof(double));
        for (int i = 0; i < n; ++i) {
            double base[8], test[8];
            std::memcpy(base, &ref[i], sizeof(base));
            std::memcpy(test, &actual[i], sizeof(test));
            for (int j = 0; j < 8; ++j) {
                const double scale = std::max(1., std::abs(base[j]));
                const double error = std::abs(test[j] - base[j]) / scale;
                max_error = std::max(error, max_error);
                if (!std::isfinite(base[j]) || !std::isfinite(test[j]) ||
                    (reciprocal ? error > 1.e-12 : std::memcmp(base+j, test+j, sizeof(double)) != 0)) {
                    std::cerr << label << " failed at " << i << "," << j << ": "
                              << std::setprecision(17) << base[j] << " vs " << test[j] << "\n";
                    throw std::runtime_error(reciprocal ?
                        "reciprocal error bound exceeded" :
                        "bitwise mismatch; rebuild both kernels with -DFP_STRICT_FP=ON "
                        "(nvcc --fmad=false) to check contraction effects");
                }
                sum += test[j] * (j + 1);
            }
        }
        std::cerr << "PASS " << label << " n=" << n << " max_scaled_error=" << max_error << '\n';
        return sum;
    }

    void measure(Kernel kernel, int n, int warmup, int repeats, double checksum, const char* label) {
        for (int i = 0; i < warmup; ++i) launch(kernel, n);
        double total_ms = 0.;
        for (int i = 0; i < repeats; ++i) {
            check(cudaEventRecord(start));
            launch(kernel, n);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            total_ms += ms;
            Pair value{};
            check(cudaMemcpy(&value, output + i % n, sizeof(Pair), cudaMemcpyDeviceToHost));
            if (!std::isfinite(value.l.rho + value.r.rho)) throw std::runtime_error("bad timed output");
            std::cout << label << ',' << i << ',' << ms << ',' << checksum << '\n';
        }
        // Keep stdout machine-readable for the original CSV consumers.
        std::cerr << label << " warmup=" << warmup << " repeats=" << repeats
                  << " mean_ms=" << std::setprecision(17) << total_ms / repeats << '\n';
    }
};

int integer(const char* s) {
    std::size_t used = 0;
    int v = std::stoi(s, &used);
    if (s[used]) throw std::invalid_argument(s);
    return v;
}
} // namespace

int main(int argc, char** argv) try {
    int n = 65536, mask = 0, warmup = 5, repeats = 10;
    bool cell = false;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--cell") { cell = true; continue; }
        if (i + 1 == argc) throw std::invalid_argument(key);
        const int value = integer(argv[++i]);
        if (key == "--mask") mask = value;
        else if (key == "--count") n = value;
        else if (key == "--warmup") warmup = value;
        else if (key == "--repeats") repeats = value;
        else throw std::invalid_argument(key);
    }
    if (n < 1 || warmup < 0 || repeats < 1 || mask < 0 || mask > 63 || (cell && (mask & 1)))
        throw std::invalid_argument("Invalid sample size, mask, or cell+face combination");
    const auto wk = select_weno(mask, cell), hk = select_hllc(mask & 60);
    Device dev;
    const auto branches = branch_tests();
    dev.init(std::max(n, static_cast<int>(branches.size())));
    dev.upload(branches);
    dev.validate(hllc<0>, hk, static_cast<int>(branches.size()), mask & 8, "HLLC fallback and branches");
    dev.upload(make_input(n));
    const double wsum = dev.validate(cell ? old_cell : weno<0, false>, wk, n, mask & 2, "WENO");
    const double hsum = dev.validate(hllc<0>, hk, n, mask & 8, "HLLC");
    std::cout << std::setprecision(17) << "kernel,sample,ms,checksum\n";
    dev.measure(wk, n, warmup, repeats, wsum, cell ? "weno_cell" : "weno");
    dev.measure(hk, n, warmup, repeats, hsum, "hllc");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "arithmetic_bench: " << e.what() << '\n';
    return 1;
}
