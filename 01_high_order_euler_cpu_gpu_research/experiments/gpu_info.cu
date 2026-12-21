#include <cuda_runtime.h>
#include <iostream>
int main() {
    cudaDeviceProp p{};
    int i,driver,rt;
    if(cudaGetDevice(&i)!=cudaSuccess || cudaGetDeviceProperties(&p,i)!=cudaSuccess ||
       cudaDriverGetVersion(&driver)!=cudaSuccess || cudaRuntimeGetVersion(&rt)!=cudaSuccess) {
        std::cerr<< "No accessible CUDA device or runtime\n"; return 1;
    }
    std::cout<<"{\"gpu_name\":\""<<p.name<<"\",\"compute_capability\":\""<<p.major<<"."<<p.minor
        <<"\",\"sm_count\":"<<p.multiProcessorCount<<",\"registers_per_sm\":"<<p.regsPerMultiprocessor
        <<",\"shared_memory_per_sm\":"<<p.sharedMemPerMultiprocessor
        <<",\"max_threads_per_block\":"<<p.maxThreadsPerBlock<<",\"max_threads_per_sm\":"<<p.maxThreadsPerMultiProcessor
        <<",\"cuda_toolkit_version\":"<<CUDART_VERSION<<",\"runtime_version\":"<<rt<<",\"driver_version\":"<<driver
        <<",\"shared_memory_per_block\":"<<p.sharedMemPerBlock<<",\"max_shared_memory_optin\":"<<p.sharedMemPerBlockOptin<<"}\n";
}
