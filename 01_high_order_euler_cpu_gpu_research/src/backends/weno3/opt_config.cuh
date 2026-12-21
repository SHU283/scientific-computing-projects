#pragma once
#include "opt_types.cuh"
#include "cuda_backend.h"
#include "../common/weno_cfl.cuh"
#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <string>

#if defined(__linux__)
extern char **environ;
#endif
namespace opt {
inline void require(bool good, const std::string& reason) {
    if (!good) throw std::runtime_error("WENO-3 configuration: " + reason);
}
struct OptimizationConfig {
    Options mem;
    int bx=16, by=16, coarse=1, layout=0, width=0, flux=0, arith=0;
    int timestep=0, graph=0, batch=1, cf=0, temporal=0;
    bool deep=false, inplace=false, fused=false, constant=false, active=false;
    std::string events, description;
    explicit OptimizationConfig(bool fuse) : fused(fuse) {
        std::ostringstream summary;
        std::vector<std::string> known;
        auto get=[&](const char* suffix,const char* def) -> std::string {
            std::string name="FP_OPT_"+std::string(suffix);
            known.push_back(name);
            auto p=std::getenv(name.c_str());
            std::string value=p?p:def;
            summary << " " << suffix << "=" << value;
            return value;
        };
        auto choice=[&](const char* n,std::initializer_list<std::string> choices) {
            auto value=get(n,choices.begin()->c_str());
            auto pos=std::find(choices.begin(), choices.end(), value);
            require(pos!=choices.end(),std::string(n)+" invalid: "+value);
            return int(pos-choices.begin());
        };
        auto flag=[&](const char* n){return choice(n,{"0","1"});};
        auto pad=[&](const char* n){int k=choice(n,{"0","1","2","4"});return k==3?4:k;};
        int engine=flag("ENGINE");
        constant=flag("CONSTANT");
        const char* flags[]={"WENO_FACE_REUSE","WENO_RECIPROCAL","HLLC_PRIMITIVE_REUSE",
                             "HLLC_RECIPROCAL","HLLC_LAZY_BRANCH","HLLC_DIRECTION_TEMPLATE"};
        for (int i=0;i<6;++i) arith |= flag(flags[i])<<i;
        int cell=flag("WENO_CELL_REUSE");
        mem.lifetime=flag("REGISTER_LIFETIME");
        layout=choice("GLOBAL_LAYOUT",{"aos","soa","aosoa"});
        width=8<<choice("AOSOA_WIDTH",{"8","16","32"});
        require(layout==2 || !std::getenv("FP_OPT_AOSOA_WIDTH"),"AOSOA_WIDTH requires aosoa");
        mem.state_soa=choice("SHARED_STATE_LAYOUT",{"aos","soa"});
        mem.flux_soa=choice("SHARED_FLUX_LAYOUT",{"aos","soa"});
        mem.state_pad=pad("SHARED_STATE_PAD");
        mem.flux_pad=pad("SHARED_FLUX_PAD");
        auto shape=get("BLOCK_SHAPE","16x16");
        const std::vector<std::string> shapes={"16x16","8x8","16x8","32x4","32x8","8x32","32x16","16x4"};
        require(std::find(shapes.begin(),shapes.end(),shape)!=shapes.end(),"unsupported BLOCK_SHAPE "+shape);
        bx=std::stoi(shape); by=std::stoi(shape.substr(shape.find('x')+1));
        coarse=1<<choice("OUTPUTS_PER_THREAD",{"1","2","4"});
        flux=choice("FLUX_REUSE",{"shared","reuse_buffer","warp_hybrid","cell_centric"});
        if (cell && !std::getenv("FP_OPT_FLUX_REUSE")) flux=3;
        require(!cell || flux==3,"WENO_CELL_REUSE requires cell_centric");
        require(!(flux==3 && !cell && std::getenv("FP_OPT_WENO_CELL_REUSE")),"cell_centric conflicts with disabled cell reuse");
        mem.interior=flag("INTERIOR_FAST_PATH");
        mem.skip_corners=flag("SKIP_HALO_CORNERS");
        mem.vector_load=flag("VECTOR_LOAD");
        require(!flag("ASYNC_COPY"),"ASYNC_COPY is unavailable for a single tile without overlap");
        deep=flag("RK_DEEP_FUSION"); inplace=flag("RK_INPLACE_FINAL");
        cf=choice("CFL_FUSION",{"off","atomic","two_stage"});
        timestep=choice("TIMESTEP",{"host","device_dt","device_batch","device_graph"});
        graph=choice("GRAPH",{"off","rk","full_step","batched","conditional"});
        int steps=4<<choice("GRAPH_BATCH_STEPS",{"4","8","16","32"});
        temporal=choice("TEMPORAL",{"0","1","2"});
        events=get("EVENTS","");
        int print=flag("PRINT");
        bool tile=mem.state_soa||mem.flux_soa||mem.state_pad||mem.flux_pad||
                  mem.interior||mem.skip_corners||mem.vector_load||mem.lifetime||
                  flux||coarse!=1||shape!="16x16";
        active=engine||arith||layout||tile||deep||inplace||cf||timestep||
               graph>=2||temporal||!events.empty();
#if defined(__linux__)
        for(char** p=::environ; *p; ++p) {
            std::string key(*p);
            if (key.compare(0,7,"FP_OPT_")) continue;
            key.resize(key.find('='));
            require(std::find(known.begin(),known.end(),key)!=known.end(),"unknown "+key);
        }
#endif
        auto launch=std::getenv("FP_WENO3_LAUNCH");
        auto tile_mode=std::getenv("FP_WENO3_TILE");
        if (graph==1) require(!active && (!launch || std::string(launch)=="graph"),"rk uses the legacy graph alone");
        if (!graph && std::getenv("FP_OPT_GRAPH") && launch) require(std::string(launch)!="graph","GRAPH=off conflicts with graph launch");
        if (active) {
            require(!tile_mode || std::string(tile_mode)=="faces","experimental kernels require faces");
            require(!launch || std::string(launch)=="stream","experimental pipeline uses stream launch");
            require(!mem.vector_load || !layout,"vector load requires global AoS");
            require(!deep || fused,"deep fusion requires FP_WENO_FUSE_RK=1");
            require(!cf || fused,"next CFL fusion requires FP_WENO_FUSE_RK=1");
            require(!timestep || inplace,"device stepping requires RK_INPLACE_FINAL=1 for stable addresses");
            require((timestep==3)==(graph>=2),"device_graph requires full_step, batched or conditional");
            require(timestep==2 || graph==3 || !std::getenv("FP_OPT_GRAPH_BATCH_STEPS"),"batch size requires device_batch or batched");
            batch=(timestep==2||graph==3)?steps:1;
            require(!temporal || (fused&&!tile&&!layout&&!inplace&&!deep&&!cf&&arith<=1),
                    "TB1/2 require fused AoS 16x16, ordinary buffers, CF0 and mask 0 or 1");
            require(!graph || events.empty(),"per-kernel events require stream mode");
            require(!std::getenv("FP_CUDA_CFL_PROFILE") || std::string(std::getenv("FP_CUDA_CFL_PROFILE"))=="0","use FP_OPT_EVENTS for the experimental pipeline");
            require(!std::getenv("FP_PHASE_PROFILE") || std::string(std::getenv("FP_PHASE_PROFILE"))=="0","use FP_OPT_EVENTS for the experimental pipeline");
            require(flux<2 || shape=="32x8","warp/cell exchange requires 32x8");
            require(coarse==1 || (!flux&&!arith&&bx==16&&by*coarse==16),"coarsening uses 16x8 x2 or 16x4 x4");
            require(shape!="16x4" || coarse==4,"16x4 is the four-output specialization");
        }
        summary<<" effective_flux="<<flux<<" mask="<<arith<<" fused="<<fused<<" engine="<<active;
        description=summary.str();
        if (print) std::cerr<<"WENO_OPT"<<description<<"\n";
    }
    void validate_cfl(const fp::CflConfig& c) const {
        if (timestep || cf || layout)
            require(c.mode==fp::CflMode::stride_atomic && !c.native_max,
                    "resident/layout/fused CFL paths require FP_CUDA_CFL_MODE=stride_atomic and cas");
        if (std::getenv("FP_OPT_PRINT") && std::string(std::getenv("FP_OPT_PRINT"))=="1")
            std::cerr<<"WENO_CFL mode="<<fp::cfl_mode_name(c.mode)<<" native_max="<<c.native_max
                     <<" threads="<<c.threads<<" blocks="<<c.blocks<<"\n";
    }
};
fp::SimulationResult2D solve(const fp::RuntimeConfig&,const fp::Grid2D&,const fp::Field2D&,const OptimizationConfig&);
} // namespace opt
