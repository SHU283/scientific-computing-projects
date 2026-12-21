// Independent AoSoA indexing oracle for View (not an AoS -> AoS round trip).
#include "../src/backends/weno3/opt_types.cuh"
#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
#include <stdexcept>

using namespace opt;
void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

__global__ void copy_view(View from, View to, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) to.store(i,from.load(i));
}

int main() try {
    int passed=0;
    for(int n:{1,15,32,33,1023,360000}) {
        std::vector<Q> host(n),result(n);
        for(int i=0;i<n;++i) host[i]={4.*i+1,4.*i+2,4.*i+3,4.*i+4};
        Q *aos;
        check(cudaMalloc(&aos,n*sizeof(Q)));
        for(int width:{8,16,32,n}) {
            const int cap=(n+width-1)/width*width;
            std::vector<double> expected(4*cap,-1.),actual(4*cap);
            int next=1;
            for(int group=0;group<cap;group+=width)
                for(int lane=0;lane<width && group+lane<n;++lane)
                    for(int k=0;k<4;++k) expected[4*group+width*k+lane]=next++;
            double *packed;
            check(cudaMalloc(&packed,cap*sizeof(Q)));
            std::fill(actual.begin(),actual.end(),-1.);
            check(cudaMemcpy(packed,actual.data(),cap*sizeof(Q),cudaMemcpyHostToDevice));
            check(cudaMemcpy(aos,host.data(),n*sizeof(Q),cudaMemcpyHostToDevice));
            View a{aos,0},b{packed,size_t(width)};
            copy_view<<<(n+127)/128,128>>>(a,b,n);
            check(cudaGetLastError());
            check(cudaMemcpy(actual.data(),packed,cap*sizeof(Q),cudaMemcpyDeviceToHost));
            if(actual!=expected) throw std::runtime_error("layout or untouched padding mismatch");
            check(cudaMemset(aos,0,n*sizeof(Q)));
            copy_view<<<(n+127)/128,128>>>(b,a,n);
            check(cudaGetLastError());
            check(cudaMemcpy(result.data(),aos,n*sizeof(Q),cudaMemcpyDeviceToHost));
            if(std::memcmp(result.data(),host.data(),n*sizeof(Q))) throw std::runtime_error("AoS restore mismatch");
            check(cudaFree(packed));
            ++passed;
        }
        check(cudaFree(aos));
    }
    std::cout<<"PASS plane layout, padding and restore cases="<<passed<<"\n";
} catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
