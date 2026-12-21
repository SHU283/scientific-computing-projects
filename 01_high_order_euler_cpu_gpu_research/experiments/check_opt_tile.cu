// Standalone oracle for OPT-06..10. Build with nvcc --fmad=false -std=c++17 -O3 -arch=sm_86
// -Iinclude experiments/check_opt_tile.cu -o build/check_opt_tile
#include "../src/backends/weno3/opt_tile.cuh"
#include "../src/backends/weno3/split.cuh"
#include <iostream>
#include <vector>
#include <random>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <algorithm>

using namespace opt;

struct Report {
    int mismatch_cases=0;
    size_t affected_cells=0;
    double max_abs=0;
} report;

static void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<int B,int Y,int F,int C>
__global__ void test_tile(View input,Q* out,Q* centers,int nx,int ny,int periodic,Options o,
                          double gamma,double idx,double idy) {
    extern __shared__ __align__(16) unsigned char smem[];
    Q v[C], center[C];
    Tile<B,Y,F,0,C>::run(input,nx,ny,gamma,idx,idy,periodic,o,smem,v,center);
    int x=blockIdx.x*B+threadIdx.x, y=blockIdx.y*Y*C+threadIdx.y;
    for(int k=0;k<C;++k,y+=Y) if(x<nx && y<ny) {
        out[y*nx+x]=v[k]; centers[y*nx+x]=center[k];
    }
}

struct Oracle {
    int nx,ny,periodic,shared_limit;
    size_t bytes;
    Q *d_in=nullptr,*d_out=nullptr,*d_center=nullptr;
    std::vector<Q> input,expected,output;
    Oracle(int x, int y, int bc, int limit, bool constant)
        : nx(x),ny(y),periodic(bc),shared_limit(limit),bytes(size_t(x)*y*sizeof(Q)),
          input(x*y),expected(x*y),output(x*y) {
        std::mt19937 gen(1701);
        std::uniform_real_distribution<double> rand(-1.,1.);
        for (auto& q:input) {
            const double r=1+.6*rand(gen),u=2*rand(gen),v=2*rand(gen);
            q=constant ? Q{1.,0.25,0.5,3.0} : Q{r,r*u,r*v,(1+.9*rand(gen))/.4+.5*r*(u*u+v*v)};
        }
        check(cudaMalloc(&d_in,bytes)); check(cudaMalloc(&d_out,bytes)); check(cudaMalloc(&d_center,bytes));
        check(cudaMemcpy(d_in,input.data(),bytes,cudaMemcpyHostToDevice));
        fp_cuda_weno3_tiled_rhs_kernel<true><<<dim3((nx+15)/16,(ny+15)/16),dim3(16,16)>>>(
            d_in,d_out,nx,ny,1.4,nx*1.,ny*1.,bc);
        check(cudaGetLastError());
        check(cudaMemcpy(expected.data(),d_out,bytes,cudaMemcpyDeviceToHost));
        if (constant) for(auto q:expected)
            if(q.rho!=0 || q.mom_x!=0 || q.mom_y!=0 || q.energy!=0)
                throw std::runtime_error("nonzero constant-field RHS");
    }
    ~Oracle(){cudaFree(d_in);cudaFree(d_out);cudaFree(d_center);}

    template<int B,int Y,int F,int C=1>
    void test(int& passed,int& skipped,int mode) {
        Options o;
        o.state_soa=mode&1; o.flux_soa=(mode>>1)&1;
        o.state_pad=mode?1<<(mode-1):0;
        o.flux_pad=mode?4>>(mode-1):0;
        o.interior=mode>0; o.skip_corners=mode>=2; o.vector_load=mode==3;
        o.lifetime=mode==3 && F==0;
        const auto size=Tile<B,Y,F,0,C>::bytes(o);
        if(size>size_t(shared_limit)) { ++skipped; return; }
        auto kernel=test_tile<B,Y,F,C>;
        if(size>48*1024) check(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(size)));
        check(cudaMemset(d_out,0xff,bytes)); check(cudaMemset(d_center,0xff,bytes));
        kernel<<<dim3((nx+B-1)/B,(ny+Y*C-1)/(Y*C)),dim3(B,Y),size>>>(
            View{d_in,0},d_out,d_center,nx,ny,periodic,o,1.4,nx*1.,ny*1.);
        check(cudaGetLastError());
        bool mismatch=false;
        for(int k=0;k<2;++k) {
            check(cudaMemcpy(output.data(),k?d_center:d_out,bytes,cudaMemcpyDeviceToHost));
            const auto& ref=k?input:expected;
            for(size_t i=0;i<output.size();++i) if(std::memcmp(&ref[i],&output[i],sizeof(Q))) {
                if(k) throw std::runtime_error("central state mismatch");
                if(report.affected_cells==0) {
                    std::cerr<<"first mismatch "<<nx<<'x'<<ny<<" periodic="<<periodic<<" block="<<B<<'x'<<Y
                             <<" F="<<F<<" coarse="<<C<<" mode="<<mode<<" index="<<i<<'\n';
                    for(auto v:{ref[i],output[i]}) std::cerr<<std::hexfloat<<v.rho<<" "<<v.mom_x<<" "<<v.mom_y<<" "<<v.energy<<'\n';
                }
                const auto a=ref[i], b=output[i];
                for(double d:{a.rho-b.rho,a.mom_x-b.mom_x,a.mom_y-b.mom_y,a.energy-b.energy}) {
                    if(!std::isfinite(d)) throw std::runtime_error("nonfinite RHS difference");
                    report.max_abs=std::max(report.max_abs,std::abs(d));
                }
                mismatch=true;
                ++report.affected_cells;
            }
        }
        if(mismatch) ++report.mismatch_cases;
        else ++passed;
    }
};

int main(int argc,char** argv) try {
    const bool quick=argc==2 && !std::strcmp(argv[1],"--quick");
    int dev,limit,passed=0,skipped=0;
    check(cudaGetDevice(&dev)); check(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev));
    const std::pair<int,int> shapes[]={{1,1},{5,3},{33,31},{96,83},{32,16},{65,17}};
    for(auto shape: shapes) {
        if(quick && shape.first!=33) continue;
        for(int periodic: {0,1}) {
            Oracle t(shape.first,shape.second,periodic,limit,shape.first==32);
            for(int mode=0;mode<4;++mode) {
                if(quick && mode!=3) continue;
                t.test<8,8,0>(passed,skipped,mode);
                t.test<16,8,0>(passed,skipped,mode);
                t.test<16,16,0>(passed,skipped,mode);
                t.test<32,4,0>(passed,skipped,mode);
                t.test<32,8,0>(passed,skipped,mode);
                t.test<8,32,0>(passed,skipped,mode);
                t.test<32,16,0>(passed,skipped,mode);
                t.test<16,8,0,2>(passed,skipped,mode);
                t.test<16,4,0,4>(passed,skipped,mode);
                t.test<16,16,1>(passed,skipped,mode);
                t.test<32,8,1>(passed,skipped,mode);
                t.test<32,8,2>(passed,skipped,mode);
                t.test<32,8,3>(passed,skipped,mode);
            }
        }
    }
    std::cout<<(report.mismatch_cases?"FAIL":"PASS")<<" tile RHS + centers, bitwise cases="<<passed
             <<" hardware_skips="<<skipped<<" mismatched_cases="<<report.mismatch_cases
             <<" affected_cells="<<report.affected_cells<<" max_abs="<<report.max_abs<<'\n';
    return report.mismatch_cases?2:0;
} catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
