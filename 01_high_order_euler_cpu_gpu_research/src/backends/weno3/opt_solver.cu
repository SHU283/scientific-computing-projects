#include "opt_pipeline.cuh"
#include "temporal.cuh"
#include "phase_profiler.h"
#include "../common/cfl_reduction.cuh"
#include <fstream>
#include <memory>
#include <cmath>
#include <climits>
#include <iomanip>
namespace opt {
namespace {
struct Sample { double time,mx,my,dt; };

__global__ void convert(View source,View target,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) target.store(i,source.load(i));
}
__global__ void clear_pair(Clock* state,Maxima m) {
    if (!state || !state->done) { *m.x=0; *m.y=0; }
}
template<int N>
__global__ void guarded_v5(Clock* state,View field,int n,double gamma,Maxima m) {
    if (state && state->done) return;
    double2 v=make_double2(0.,0.);
    for(size_t i=size_t(blockIdx.x)*N+threadIdx.x;i<size_t(n);i+=size_t(gridDim.x)*N)
        v=DirectionalMax{}(v,speed(field.load(i),gamma));
    v=shuffle_block_max_speed<N>(v);
    if(!threadIdx.x) {
        fp::cfl_atomic_update<false>(m.x,v.x);
        fp::cfl_atomic_update<false>(m.y,v.y);
    }
}
__global__ void finish_partial(Clock* state,Maxima m,int n) {
    if (state && state->done) return;
    double2 v=make_double2(0.,0.);
    for (int i=threadIdx.x;i<n;i+=256) v=DirectionalMax{}(v,m.partial[i]);
    v=shuffle_block_max_speed<256>(v);
    if (!threadIdx.x) { *m.x=__double_as_longlong(v.x); *m.y=__double_as_longlong(v.y); }
}

__global__ void choose_dt(Clock* state,Problem p,Maxima m) {
    if (state->done) return;
    const double x=__longlong_as_double(*m.x),y=__longlong_as_double(*m.y);
    // Same two rounded products as the legacy host expression (no contraction).
    const double sum=__dadd_rn(__dmul_rn(fmax(x,1.e-12),p.ix),__dmul_rn(fmax(y,1.e-12),p.iy));
    const double raw=p.cfl/sum;
    const double dt=fmin(raw,p.stop-state->time);
    if (!isfinite(x)||!isfinite(y)||!isfinite(raw)||!(dt>0.)||!(state->time+dt>state->time)) {
        state->done=1; state->error=1; return;
    }
    state->mx=x; state->my=y; state->dt=dt;
}
__global__ void commit(Clock* s,Problem p,Sample* log) {
    if (s->done) return;
    s->time+=s->dt;
    if (log) log[s->step]={s->time,s->mx,s->my,s->dt};
    ++s->step;
    s->done=s->time>=p.stop || s->step>=p.max_steps;
}
#if CUDART_VERSION >= 12040
__global__ void condition(Clock* s,cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle,!s->done);
}
#endif
template<RkStage S>
__global__ void update(Task t,View rhs,int n) {
    if(t.clock && t.clock->done) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        auto q=t.in.load(i);
        auto base=S==RkStage::euler?q:t.base.load(i);
        t.out.store(i,rk_cell<S>(base,q,rhs.load(i),t.clock?t.clock->dt:t.dt));
    }
}
} // namespace
} // namespace opt

namespace opt {
namespace {
struct Storage {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    std::vector<void*> allocations;
    Storage() { allocations.reserve(18); check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream"); }
    template<class T> T* alloc(size_t n=1) {
        T* data{};
        check(cudaMalloc(&data,n*sizeof(T)),"solver allocation");
        allocations.push_back(data);
        return data;
    }
    ~Storage() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        for (auto a:allocations) cudaFree(a);
        cudaStreamDestroy(stream);
    }
};

struct Events {
    cudaEvent_t pool[32]{};
    int next=2;
    struct Span { const char* name; int first,last; };
    Span spans[14]{};
    int count=0;
    cudaStream_t stream{};
    std::ofstream file;
    void open(const std::string& path,cudaStream_t s) {
        if(path.empty()) return;
        stream=s;
        file.open(path);
        if(!file) throw std::runtime_error("Cannot write FP_OPT_EVENTS");
        file<<"step,kernel,ms\n"<<std::setprecision(10);
        for(auto& e:pool) check(cudaEventCreate(&e),"event create");
        check(cudaEventRecord(pool[0],s),"solver start");
    }
    int mark() {
        if(!stream) return 0;
        check(cudaEventRecord(pool[next],stream),"event mark");
        return next++;
    }
    void end(const char* name,int first) {
        if(stream) spans[count++]={name,first,mark()};
    }
    void write(int n,Span span) {
        float ms;
        check(cudaEventElapsedTime(&ms,pool[span.first],pool[span.last]),"time interval");
        file<<n<<','<<span.name<<','<<ms<<'\n';
    }
    void flush(int step) {
        if(!stream) return;
        check(cudaEventSynchronize(pool[next-1]),"step events");
        for(int i=0;i<count;++i) write(step,spans[i]);
        next=2;count=0;
    }
    void finish() {
        if(!stream) return;
        check(cudaEventRecord(pool[1],stream),"solver end");
        check(cudaEventSynchronize(pool[1]),"solver events");
        write(0,{"solver",0,1});
        if(!file) throw std::runtime_error("writing FP_OPT_EVENTS");
    }
    ~Events() { for(auto e:pool) if(e) cudaEventDestroy(e); }
};

void write_trace(const char* path,const std::vector<Sample>& trace) {
    if(!path) return;
    std::ofstream f(path);
    f<<"step,time,mx,my,dt,stage1_ms,stage2_ms,chain_ms,step_ms\n"<<std::setprecision(17);
    int step=0;
    for(auto r:trace) f<<++step<<','<<r.time<<','<<r.mx<<','<<r.my<<','<<r.dt<<",0,0,0,0\n";
    if(!f) throw std::runtime_error("writing FP_CUDA_CFL_TRACE");
}
} // namespace

fp::SimulationResult2D solve(const fp::RuntimeConfig& config,const fp::Grid2D& grid,
                           const fp::Field2D& initial,const OptimizationConfig& o) {
    using Profile=fp::PhaseProfile;
    const auto start=Profile::Clock::now();
    const size_t count=size_t(grid.nx)*grid.ny;
    require(grid.nx>0 && grid.ny>0 && count<=INT_MAX && count==initial.cells.size(),"invalid field dimensions");
    require(std::isfinite(config.cfl)&&config.cfl>0 && std::isfinite(config.final_time) &&
            config.max_steps>=0,"invalid CFL/time/step limit");
    require(o.batch==1 || o.events.empty(),"per-step events require a single step per submission");
    require(!o.flux || !o.mem.lifetime,"sequential x consumption is implicit in F1-F3");
    const int n=int(count);
    const Problem p{grid.nx,grid.ny,config.boundary=="periodic",config.max_steps,
                    config.gamma,1./fp::dx(grid),1./fp::dy(grid),config.cfl,config.final_time};
    const auto cfl=fp::weno_cfl_config(n);
    o.validate_cfl(cfl);
    const auto block=select_tile(o,p);
    const auto temporal=o.temporal?select_temporal(o,p):Launch{};
    const int partial_count=int(block.grid.x*block.grid.y);
    const bool device=o.timestep!=0;
    const char* trace_path=std::getenv("FP_CUDA_CFL_TRACE");
    const size_t width=o.layout==0?0:o.layout==1?count:size_t(o.width);
    const size_t cells=width?((count+width-1)/width)*width:count;
    std::vector<Sample> history;
    Clock clock{};
    clock.done=!(p.stop>0 && p.max_steps>0);
    fp::SimulationResult2D result;
    result.grid=grid;
    result.field.nx=p.nx; result.field.ny=p.ny;
    result.field.cells.resize(count);
    {
        Storage buffers;
        auto stream=buffers.stream;
        Events events;
        auto field=[&](){ return View{buffers.alloc<Q>(cells),width}; };
        View base=field(),s1=o.temporal?View{}:field(),s2=o.temporal==2?View{}:field();
        View next=o.inplace?base:field();
        View rhs[3]{};
        if (!o.fused) for(auto& r:rhs) r=field();
        View io=width?View{buffers.alloc<Q>(count),0}:base;
        Maxima m{buffers.alloc<Word>(),buffers.alloc<Word>(),nullptr};
        if (o.cf==2 || cfl.two_stage()) m.partial=buffers.alloc<double2>(o.cf==2?partial_count:cfl.blocks);
        Clock* state=device?buffers.alloc<Clock>():nullptr;
        Sample* log=device && trace_path && !clock.done ? buffers.alloc<Sample>(p.max_steps):nullptr;
        std::vector<Q> constant;
        if (o.constant) constant.assign(count,Q{1.,0.25,-0.125,2.5390625});
        const int linear=1+(n-1)/256;
        events.open(o.events,stream);
        check(cudaMemcpyAsync(io.ptr,o.constant?constant.data():initial.cells.data(),count*sizeof(Q),
                             cudaMemcpyHostToDevice,stream),"upload");
        if(width) convert<<<linear,256,0,stream>>>(io,base,n);
        if(device) check(cudaMemcpyAsync(state,&clock,sizeof(clock),cudaMemcpyHostToDevice,stream),"clock init");
        check(cudaStreamSynchronize(stream),"initialize solver");

        auto reduce=[&] {
            const int e=events.mark();
            if (!width && (!device || (o.batch==1 && o.graph!=4))) {
                fp::launch_weno_cfl(cfl,static_cast<Q*>(base.ptr),n,p.gamma,m.x,m.y,m.partial,stream);
            } else {
                // Batched submissions must not even reset maxima after termination.
                clear_pair<<<1,1,0,stream>>>(state,m);
                if(cfl.threads==128) guarded_v5<128><<<cfl.blocks,128,0,stream>>>(state,base,n,p.gamma,m);
                else if(cfl.threads==256) guarded_v5<256><<<cfl.blocks,256,0,stream>>>(state,base,n,p.gamma,m);
                else guarded_v5<512><<<cfl.blocks,512,0,stream>>>(state,base,n,p.gamma,m);
            }
            events.end("cfl",e);
        };
        auto stages=[&] {
            Task t{p,o.mem,base,base,s1,state,clock.dt,1,int(o.deep),0,m};
            if(o.temporal) {
                int e=events.mark();
                t.out=o.temporal==1?s2:next;
                temporal.submit(t,stream);
                events.end(o.temporal==1?"temporal12":"temporal123",e);
            }
            const char* spatial_names[]={"rhs1","rhs2","rhs3"};
            const char* update_names[]={"rk1","rk2","rk3"};
            const char* fused_names[]={"fused1","fused2","fused3"};
            for(int j=o.temporal?o.temporal+1:0;j<3;++j) {
                t.stage=o.fused?j+1:0;
                t.in=j==0?base:j==1?s1:s2;
                View target=j==0?s1:j==1?s2:next;
                t.out=o.fused?target:rhs[j];
                t.cf=j==2?o.cf:0;
                int e=events.mark();
                if(t.cf==1) clear_pair<<<1,1,0,stream>>>(state,m);
                block.submit(t,stream);
                if(t.cf==2) finish_partial<<<1,256,0,stream>>>(state,m,partial_count);
                events.end(o.fused?fused_names[j]:spatial_names[j],e);
                if(!o.fused) {
                    t.out=target;
                    e=events.mark();
                    if(j==0) update<RkStage::euler><<<linear,256,0,stream>>>(t,rhs[j],n);
                    if(j==1) update<RkStage::rk3_middle><<<linear,256,0,stream>>>(t,rhs[j],n);
                    if(j==2) update<RkStage::rk3_final><<<linear,256,0,stream>>>(t,rhs[j],n);
                    events.end(update_names[j],e);
                }
            }
        };
        auto step=[&] {
            if(!o.cf) reduce();
            if(device) choose_dt<<<1,1,0,stream>>>(state,p,m);
            else {
                Word x,y;
                check(cudaMemcpyAsync(&x,m.x,sizeof(x),cudaMemcpyDeviceToHost,stream),"Mx");
                check(cudaMemcpyAsync(&y,m.y,sizeof(y),cudaMemcpyDeviceToHost,stream),"My");
                check(cudaStreamSynchronize(stream),"host dt");
                clock.mx=fp::cfl_decode(x);clock.my=fp::cfl_decode(y);
                double sum=std::max(clock.mx,1.e-12)*p.ix+std::max(clock.my,1.e-12)*p.iy;
                clock.dt=std::min(p.cfl/sum,p.stop-clock.time);
                require(clock.dt>0 && clock.time+clock.dt>clock.time && std::isfinite(sum),"invalid time advance");
            }
            stages();
            if(device) commit<<<1,1,0,stream>>>(state,p,log);
            check(cudaGetLastError(),"time step");
        };

        // The initial V5 must be outside capture. In stream mode keep it
        // inside the first step event, just as for standalone CFL.
        bool need_initial=o.cf && !clock.done;
        if(need_initial && o.graph>=2) { reduce(); need_initial=false; }
        if(o.graph>=2 && !clock.done) {
            if(o.graph==4) {
#if CUDART_VERSION >= 12040
                int driver;
                check(cudaDriverGetVersion(&driver),"query CUDA driver");
                require(driver>=12040,"conditional graph requires a compatible driver");
                check(cudaGraphCreate(&buffers.graph,0),"create WHILE graph");
                cudaGraphConditionalHandle handle{};
                check(cudaGraphConditionalHandleCreate(&handle,buffers.graph,1,cudaGraphCondAssignDefault),"create WHILE handle");
                cudaGraphNodeParams params{};
                params.type=cudaGraphNodeTypeConditional;
                params.conditional.handle=handle;
                params.conditional.type=cudaGraphCondTypeWhile;
                params.conditional.size=1;
                cudaGraphNode_t node{};
                check(cudaGraphAddNode(&node,buffers.graph,nullptr,0,&params),"WHILE node");
                cudaGraph_t body=params.conditional.phGraph_out[0];
                check(cudaStreamBeginCaptureToGraph(stream,body,nullptr,nullptr,0,cudaStreamCaptureModeThreadLocal),"WHILE capture");
                step();
                condition<<<1,1,0,stream>>>(state,handle);
                check(cudaStreamEndCapture(stream,&body),"WHILE end");
#else
                throw std::runtime_error("Conditional WHILE unavailable in this CUDA build (requires Toolkit >=12.4). Use batched.");
#endif
            } else {
                check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"full step capture");
                for(int j=0;j<o.batch;++j) step();
                check(cudaStreamEndCapture(stream,&buffers.graph),"end full step capture");
            }
            check(cudaGraphInstantiate(&buffers.exec,buffers.graph,nullptr,nullptr,0),"time graph instantiate");
        }

        while(!clock.done) {
            const int e=events.mark();
            if(need_initial) { reduce(); need_initial=false; }
            if(buffers.exec) check(cudaGraphLaunch(buffers.exec,stream),"time graph launch");
            else for(int j=0;j<o.batch;++j) step();
            events.end("step",e);
            if(device) {
                // Control only. dt and directional maxima stay on the GPU.
                int done;
                check(cudaMemcpyAsync(&done,&state->done,sizeof(done),cudaMemcpyDeviceToHost,stream),"termination flag");
                check(cudaStreamSynchronize(stream),"complete submission");
                clock.done=done;
                if(!o.events.empty()) ++clock.step;
            } else {
                check(cudaStreamSynchronize(stream),"host step");
                clock.time+=clock.dt; ++clock.step;
                if(trace_path) history.push_back({clock.time,clock.mx,clock.my,clock.dt});
                clock.done=clock.time>=p.stop || clock.step>=p.max_steps;
                if(!o.inplace) std::swap(base,next);
            }
            events.flush(clock.step);
        }
        if(device) {
            check(cudaMemcpy(&clock,state,sizeof(clock),cudaMemcpyDeviceToHost),"final clock");
            if(clock.error) throw std::runtime_error("Device CFL cannot advance physical time");
            if(log) {
                history.resize(clock.step);
                check(cudaMemcpy(history.data(),log,history.size()*sizeof(Sample),cudaMemcpyDeviceToHost),"time trace");
            }
        }
        if(width) convert<<<linear,256,0,stream>>>(base,io,n);
        check(cudaMemcpyAsync(result.field.cells.data(),width?io.ptr:base.ptr,count*sizeof(Q),
                              cudaMemcpyDeviceToHost,stream),"final state");
        check(cudaStreamSynchronize(stream),"final transfer");
        events.finish();
    }
    result.final_time=clock.time; result.steps=clock.step;
    Profile profile;
    profile.total_s=Profile::elapsed(start);
    profile.print("weno3","cuda",p.nx,p.ny,clock.step);
    write_trace(trace_path,history);
    if(const char* path=std::getenv("FP_CUDA_CFL_STATE")) {
        std::ofstream f(path,std::ios::binary);
        if(!f.write(reinterpret_cast<const char*>(result.field.cells.data()),count*sizeof(Q)))
            throw std::runtime_error("Cannot write FP_CUDA_CFL_STATE");
    }
    return result;
}
} // namespace opt
