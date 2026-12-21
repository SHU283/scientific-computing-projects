#pragma once

#include <cuda_runtime.h>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

enum class WenoLaunch { baseline, stream, graph };

WenoLaunch weno3_launch_mode() {
    const char* setting = std::getenv("FP_WENO3_LAUNCH");
    const std::string mode = setting ? setting : "baseline";
    if (mode == "baseline") return WenoLaunch::baseline;
    if (mode == "stream") return WenoLaunch::stream;
    if (mode == "graph") return WenoLaunch::graph;
    throw std::runtime_error("FP_WENO3_LAUNCH expects baseline, stream or graph");
}

// Each ping-pong direction has fixed field pointers. Only the three RK
// update nodes need new arguments when the accepted CFL step changes.
struct RkGraph {
    cudaGraph_t definition{};
    cudaGraphExec_t executable{};
    cudaGraphNode_t nodes[6]{};
    double previous_dt = -1.0;
    RkGraph() = default;
    RkGraph(const RkGraph&) = delete;
    RkGraph& operator=(const RkGraph&) = delete;
    ~RkGraph() {
        if (executable) cudaGraphExecDestroy(executable);
        if (definition) cudaGraphDestroy(definition);
    }

    template<typename Kernel, typename... Args>
    void submit(int i, bool graph, bool update_args, Kernel kernel,
                dim3 grid, dim3 block, Args... args) {
        submit_shared(i,graph,update_args,kernel,grid,block,0,args...);
    }

    template<typename Kernel, typename... Args>
    void submit_shared(int i, bool graph, bool update_args, Kernel kernel,
                       dim3 grid, dim3 block, size_t shared, Args... args) {
        void* arguments[] = {static_cast<void*>(&args)...};
        cudaKernelNodeParams params{};
        params.func = reinterpret_cast<void*>(kernel);
        params.gridDim = grid;
        params.blockDim = block;
        params.sharedMemBytes = static_cast<unsigned>(shared);
        params.kernelParams = arguments;
        if (!graph) {
            check_cuda(cudaLaunchKernel(params.func, grid, block, arguments, shared, nullptr),
                       "RK kernel launch");
        } else if (!executable) {
            if (!definition) check_cuda(cudaGraphCreate(&definition, 0), "RK graph create");
            check_cuda(cudaGraphAddKernelNode(&nodes[i], definition,
                       i ? &nodes[i-1] : nullptr, i ? 1 : 0, &params), "RK graph add node");
        } else if (update_args) {
            check_cuda(cudaGraphExecKernelNodeSetParams(executable, nodes[i], &params),
                       "RK graph update dt");
        }
    }

    void replay(double dt) {
        if (!executable) {
            check_cuda(cudaGraphInstantiate(&executable, definition, nullptr, nullptr, 0),
                       "RK graph instantiate");
        }
        check_cuda(cudaGraphLaunch(executable, nullptr), "RK graph launch");
        previous_dt = dt;
    }
};

}  // namespace
