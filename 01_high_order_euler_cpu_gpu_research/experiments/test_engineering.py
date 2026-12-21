"""Host-only tests of the experiment protocol. No synthetic timings are archived."""
import csv
import math
from pathlib import Path
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import benchmark
import cuda_variants
from eng_check import CONSTANT, Reference, history
from eng_plans import design, ARITH, B1
import run_ablation as bench
import run_stepwise as stepwise
import run_hllc_group as hllc
import run_autotune as tune


def args(*argv):
    return bench.params(bench.parser().parse_args(argv))


class Design(unittest.TestCase):
    def test_hllc_group(self):
        for size in stepwise.SIZES:
            w2=stepwise.seed(size) | {stepwise.FIRST:"0",hllc.SECOND:"1"}
            group=hllc.make_plan(w2)
            self.assertTrue(group["B1"]["validation_only"])
            self.assertEqual(list(group)[1:],list(hllc.ARMS))
            for i,tag in enumerate(hllc.ARMS):
                env=group[tag]["env"]
                self.assertEqual({k:v for k,v in env.items() if k not in hllc.FACTORS},w2)
                self.assertEqual(group[tag]["timing_parent"],"H0")
                mask=sum(1<<j for j,key in enumerate(ARITH) if env.get("FP_OPT_"+key)=="1")
                self.assertEqual(mask,2+4*i)
            with self.assertRaises(ValueError):
                hllc.make_plan(w2 | {stepwise.FIRST:"1"})

    def test_stepwise(self):
        for size in stepwise.SIZES:
            env=stepwise.seed(size) | {stepwise.FIRST:"0"}
            plan=stepwise.pair(env,stepwise.FIRST,"1")
            self.assertEqual(plan["Trial"]["env"],env | {stepwise.FIRST:"1"})
            self.assertEqual("FP_CUDA_CFL_BLOCKS" in env,size=="1024x1024")
            self.assertEqual(env["FP_CUDA_CFL_ATOMIC"],"max")
            rows=[dict(experiment_id=k,solver_time_ms=t,correctness_pass=True)
                  for k,t in (("Current",2),("Trial",1))]
            chosen=stepwise.select(rows,plan)
            self.assertEqual(chosen["winner"],"Trial")
            next_pair=stepwise.pair(chosen["env"],"FP_OPT_HLLC_PRIMITIVE_REUSE","1")
            self.assertEqual(next_pair["Current"]["env"],plan["Trial"]["env"])
            rows[1]["solver_time_ms"]=3
            self.assertEqual(stepwise.select(rows,plan)["env"],env)
            rows[1]["correctness_pass"]=False
            with self.assertRaises(ValueError):
                stepwise.select(rows,plan)

    def test_parents_and_specializations(self):
        for suite in ("quick","single","cumulative","loo","interaction","all","convergence"):
            plan=design(args("--suite",suite))
            self.assertEqual(plan["B1"]["env"],B1)
            for tag,r in plan.items():
                if tag!="B1":
                    self.assertIn(r["parent"],plan)
                env=r["env"]
                shape=env.get("FP_OPT_BLOCK_SHAPE","16x16")
                flux=env.get("FP_OPT_FLUX_REUSE","shared")
                mask=sum((1<<i) for i,k in enumerate(ARITH) if env.get("FP_OPT_"+k)=="1")
                if flux!="shared":
                    self.assertNotIn("FP_OPT_REGISTER_LIFETIME",env)
                if shape=="16x16" and flux=="shared":
                    self.assertIn(mask,(0,1,2,3,4,5,6,8,10,14,16,17,18,20,21,22,26,30,32,33,37,49,52,53,63))
                elif shape=="32x8" and flux in ("shared","warp_hybrid"):
                    self.assertIn(mask,(0,1,5,21))
                else:
                    self.assertEqual(mask,0)
                if env.get("FP_OPT_TIMESTEP","host")!="host":
                    self.assertEqual(env["FP_OPT_RK_INPLACE_FINAL"],"1")
        plan=design(args("--suite","single","--ids","F2"))
        self.assertEqual(list(plan),["B1","E0","A10","F2"])
        self.assertEqual(plan["F2"]["parent"],"A10")

    def test_tuner(self):
        gpu=dict(max_shared_memory_optin=49152,shared_memory_per_block=49152,max_threads_per_block=1024,sm_count=13)
        self.assertIsNotNone(tune.resource_limit({"FP_OPT_BLOCK_SHAPE":"32x16"},gpu))
        self.assertIsNone(tune.resource_limit(B1,gpu))
        for k in range(5):
            self.assertTrue(list(tune.candidates(k,B1,gpu,False)))

    def test_stats(self):
        self.assertEqual((args().warmup,args().repeats),(5,10))
        example=bench.stats([2,3,19])
        self.assertEqual(example["statistic"],"mean")
        self.assertEqual(example["solver_time_ms"],8)
        self.assertEqual(example["mean_ms"],8)
        self.assertEqual(example["median_ms"],3)
        self.assertEqual(bench.stats([1])["std_ms"],"N/A")

    def test_cuda_entry_points(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            d=Path(tmp)
            (d/"final_project").touch()
            text="time steps : 1\n2D density error L1 : 0\n2D density error L2 : 0\n2D density error Linf : 0"
            argv=["benchmark","--build-dir",tmp,"--backends","cuda","--methods","weno3",
                  "--resolutions","16","--output",str(d/"timed.csv")]
            with patch("sys.argv",argv),patch.object(benchmark,"timed_run",
                      side_effect=[(x,text) for x in [60]*5+[1]*9+[11]]) as timer:
                benchmark.main()
                self.assertEqual(timer.call_count,15)
            with (d/"timed.csv").open() as stream:
                rec=next(csv.DictReader(stream))
            self.assertEqual(float(rec["mean_seconds"]),2)
            argv=["variants","--build-dir",tmp,"--compare-tiling","--sizes","16","--output",str(d/"variants")]
            seen={}
            def timer(*args,tile):
                n=seen[tile]=seen.get(tile,0)+1
                return (100 if n<=5 else 2 if tile=="off" else 21 if n==15 else 1),1
            with patch("sys.argv",argv),patch.object(cuda_variants,"run",timer), \
                 patch.object(cuda_variants,"check_fields"),patch.object(cuda_variants.subprocess,"check_output",return_value="gpu"):
                cuda_variants.main()
            self.assertEqual(list(seen.values()),[15]*3)
            with (d/"variants/summary.csv").open() as stream:
                result={r["tile"]:r for r in csv.DictReader(stream)}
            self.assertEqual(float(result["faces"]["mean_s"]),3)
            self.assertAlmostEqual(float(result["faces"]["speedup_vs_baseline"]),2/3)

    def test_trace(self):
        row=dict(step=1,dt=.1,time=.1,mx=2.,my=3.)
        self.assertEqual(history([row],1,.1),[(2.,3.,.1,.1)])
        for bad in (dict(step=2),dict(time=.11),dict(my=math.inf),dict(dt=math.nan)):
            with self.assertRaises(ValueError):
                history([row|bad],1,.1)

    def test_state(self):
        trace=[(2.,3.,.1,.1)]
        ref=Reference(CONSTANT,trace,CONSTANT,"gaussian_advection_2d")
        reciprocal={"FP_OPT_WENO_RECIPROCAL":"1"}
        self.assertTrue(ref.compare(CONSTANT,trace,{})["correctness_pass"])
        one_ulp=struct.pack("=d",math.nextafter(1.,2.))+CONSTANT[8:]
        self.assertFalse(ref.compare(one_ulp,trace,{})["correctness_pass"])
        self.assertTrue(ref.compare(one_ulp,trace,reciprocal)["correctness_pass"])
        large=struct.pack("=d",1.1)+CONSTANT[8:]
        self.assertFalse(ref.compare(large,trace,reciprocal)["correctness_pass"])
        with self.assertRaises(ValueError):
            ref.compare(struct.pack("=dddd",1.,0.,0.,-1.),trace,reciprocal)
        with self.assertRaises(ValueError):
            ref.compare(struct.pack("=dddd",1.,0.,0.,math.nan),trace,{})

    def test_driver(self):
        def solver(exe,logs,name,case,nx,ny,stop,env,csv_path):
            (logs/(name+".log")).write_text("WENO_OPT engine=1\nWENO_RESOURCE registers=60 static_shared=8 dynamic_shared=100 local=0 blocks_per_sm=2")
            if "FP_CUDA_CFL_STATE" in env:
                Path(env["FP_CUDA_CFL_STATE"]).write_bytes(CONSTANT*(nx*ny))
            if "FP_CUDA_CFL_TRACE" in env:
                Path(env["FP_CUDA_CFL_TRACE"]).write_text(f"step,time,mx,my,dt\n1,{stop},2,3,{stop}\n")
            if "FP_OPT_EVENTS" in env:
                Path(env["FP_OPT_EVENTS"]).write_text("step,kernel,ms\n1,cfl,0.1\n")
            if csv_path!="none":
                Path(csv_path).write_text("identical legacy data")
            return (.01 if env.get("FP_OPT_ENGINE") else .02),int(stop>0),.05
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench,"run",solver):
            d=Path(tmp)
            (d/"final_project").touch()
            a=args("--suite","single","--build-dir",str(d),"--sizes","7x3","--ids","B0","F2",
                   "--legacy-exe",str(d/"final_project"),"--warmup","1","--repeats","2","--events")
            p=design(a)
            summary=bench.execute(a,p,d/"abc",dict(gpu_name="test"))
            self.assertEqual(next(r for r in summary if r["experiment_id"]=="E0")["speedup"],2.)
            with (d/"abc/samples.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),len(p)*3)
            with (d/"abc/kernel_stats.csv").open() as f:
                cfl_rows=[r for r in csv.DictReader(f) if r["kernel"]=="cfl" and r["experiment_id"]=="E0"]
            self.assertEqual([r["sample"] for r in cfl_rows],["0","1"])
            self.assertEqual(next(r["cfl_time_ms"] for r in summary if r["experiment_id"]=="E0"),.1)
            for file in ("report.md","solver.svg","environment.json","config.json","kernel_stats.csv","correctness.csv","summary.csv"):
                self.assertTrue((d/"abc"/file).is_file())
            with self.assertRaises(FileExistsError):
                bench.execute(a,p,d/"abc",dict(gpu_name="test"))
            strict=d/"strict"
            strict.mkdir()
            (strict/"final_project").touch()
            for build,flag in ((d,"OFF"),(strict,"ON")):
                (build/"CMakeCache.txt").write_text(f"FP_STRICT_FP:BOOL={flag}\nFP_ENABLE_CUDA:BOOL=ON\n")
            a.fma_control_dir=strict
            with patch.object(bench,"gpu_info",return_value=dict(gpu_name="test")):
                pair=stepwise.pair(stepwise.seed("600x600"),stepwise.FIRST,"1")
                paired=bench.execute(a,pair,d/"paired")
                self.assertEqual([r["experiment_id"] for r in paired],["Current","Trial"])
                self.assertTrue(all(r["speedup_vs_B1"]=="N/A" and r["speedup"]==1 for r in paired))
                with (d/"paired/samples.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))),6)
                bench.execute(a,p,d/"control")
                self.assertTrue((d/"control/fma_control.json").exists())
                with (d/"control/correctness.csv").open() as f:
                    rows=list(csv.DictReader(f))
                    self.assertEqual(next(r for r in rows if r["experiment_id"]=="F2")["comparison"],
                                     "controlled_contraction")
                a.fma_control_dir=d
                with self.assertRaises(ValueError):
                    bench.execute(a,p,d/"bogus")
                self.assertTrue((d/"bogus/FAILED.json").exists())
            a.fma_control_dir=None
            def bad_timer(*params):
                if params[2].endswith("_run0"):
                    return 0.,1,.01
                return solver(*params)
            with patch.object(bench,"run",bad_timer),self.assertRaises(ValueError):
                bench.execute(a,p,d/"failed",dict(gpu_name="test"))
            self.assertTrue((d/"failed/FAILED.json").exists())
            self.assertIn("Timer or step count mismatch",(d/"failed/samples.csv").read_text())

    def test_mean_winner_keeps_slow_sample_and_drops_warmups(self):
        def solver(exe,logs,name,case,nx,ny,stop,env,csv_path):
            (logs/(name+".log")).write_text("WENO_OPT engine=1")
            if "FP_CUDA_CFL_STATE" in env:
                Path(env["FP_CUDA_CFL_STATE"]).write_bytes(CONSTANT*(nx*ny))
            if "FP_CUDA_CFL_TRACE" in env:
                Path(env["FP_CUDA_CFL_TRACE"]).write_text(f"step,time,mx,my,dt\n1,{stop},2,3,{stop}\n")
            if "_run-" in name:
                return .5,1,.6
            if "_Trial_run" in name:
                return (.031 if name.endswith("run9") else .001),1,.05
            return .003,int(stop>0),.05
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench,"run",solver):
            d=Path(tmp)
            (d/"final_project").touch()
            a=args("--suite","single","--build-dir",str(d),"--sizes","7x3")
            plan=stepwise.pair(stepwise.seed("600x600"),stepwise.FIRST,"1")
            rows=bench.execute(a,plan,d/"mean",dict(gpu_name="test"))
            by_id={r["experiment_id"]:r for r in rows}
            self.assertEqual(by_id["Trial"]["median_ms"],1)
            self.assertEqual(by_id["Trial"]["mean_ms"],4)
            self.assertEqual(by_id["Trial"]["speedup"],.75)
            self.assertEqual(stepwise.select(rows,plan)["winner"],"Current")
            with (d/"mean/samples.csv").open() as f:
                raw=list(csv.DictReader(f))
            self.assertEqual((len(raw),sum(r["warmup"]=="True" for r in raw)),(30,10))


if __name__=="__main__":
    unittest.main()
