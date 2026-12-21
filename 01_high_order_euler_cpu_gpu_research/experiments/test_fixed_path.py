"""Offline checks for the default ablation entry and its fixed CUDA dispatch."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from run_fixed_step import (ALIASES, BITS, COMPILED, GRIDS, LAYOUT, TABLES, GLOBAL, GLOBAL_NAMES,
                            flags, main, make_pair, read_mask, read_shape, step_plan)
from profile_fast_faces import profile_matrix, check_kernel, check_launch, NAME
from run_fixed_round import BLOCK_FLAG, OUTPUT_FLAG, FIXED_SHAPES, design
from run_fixed_layout import SHAPES, SHAPE_PAIR, PADS, STATE_PAD, FLUX_PAD, design as layout_design


class FixedPath(unittest.TestCase):
    def test_masks_and_aliases(self):
        for grid in GRIDS:
            masks, parents = design(grid)
            self.assertEqual(len(set(masks.values())), 12)
            self.assertEqual(masks["LifeOld"] ^ masks[parents["LifeOld"]], 32)
            for alias, mask in ALIASES.items():
                env = flags(grid, mask) | {"FP_WENO3_FAST_ARITH": alias}
                self.assertEqual(read_mask(grid, env), mask)
            for mask in COMPILED:
                env = flags(grid, mask)
                self.assertEqual(read_mask(grid, env), mask)
                for name, bit in BITS.items():
                    if mask ^ bit in COMPILED:
                        pair = make_pair(grid, env, name + "=toggle")
                        self.assertEqual(pair, dict(Current=mask, Trial=mask ^ bit))
                    else:
                        with self.assertRaises(ValueError):
                            make_pair(grid, env, name + "=toggle")

    def test_reject_generic_or_uncontrolled_inputs(self):
        for grid in GRIDS:
            env = flags(grid, 2)
            for k in ("FP_OPT_ENGINE", "FP_WENO_FUSE_RK", "FP_OPT_EVENTS", "FP_OPT_SHARED_STATE_LAYOUT"):
                with self.assertRaises(ValueError):
                    read_mask(grid, env | {k: "1"})
            for change in ("LAYOUT=1", "REGISTER_LIFETIME=0", "HLLC_LAZY_BRANCH=2"):
                with self.assertRaises(ValueError):
                    make_pair(grid, env, change)

    def test_layout_inheritance(self):
        for grid in GRIDS:
            with self.assertRaises(ValueError):
                read_mask(grid, flags(grid,54) | {LAYOUT:"4"})
            for layout in range(4):
                env = flags(grid,54) | {LAYOUT:str(layout)}
                for name,bit in (TABLES | {"REGISTER_LIFETIME":32}).items():
                    mm,ll,group = step_plan(grid,env,name+"=toggle")
                    self.assertEqual(group["Current"],env)
                    self.assertEqual(mm["Trial"],54 ^ (bit if bit==32 else 0))
                    self.assertEqual(ll["Trial"],layout ^ (0 if bit==32 else bit))
                    profile_matrix(dict(plans={grid:group},fixed_masks={grid:mm},fixed_layouts={grid:ll}))
                kernel = f"{NAME}<true, 54, {layout}>"
                check_kernel(kernel,"Current",54,layout)
                with self.assertRaises(ValueError):
                    check_kernel(kernel,"Current",54,layout ^ 1)

    def test_default_preview(self):
        script = Path(__file__).with_name("run_stepwise.py")
        spec = json.loads(subprocess.check_output(
            [sys.executable, "-B", str(script), "--change", "REGISTER_LIFETIME=toggle"]))
        self.assertEqual((spec["warmup"], spec["repeats"], spec["statistic"]), (5, 10, "mean"))
        self.assertEqual(set(spec["plans"]), set(GRIDS))
        for grid, pair in spec["plans"].items():
            self.assertEqual(read_mask(grid, pair["Current"]) ^ read_mask(grid, pair["Trial"]), 32)
            self.assertEqual(pair["Current"].get(GLOBAL),pair["Trial"].get(GLOBAL))
            self.assertEqual(read_shape(grid,pair["Current"]),read_shape(grid,pair["Trial"]))

    def test_shape_pairs(self):
        self.assertEqual(set(FIXED_SHAPES.values()),set((SHAPES | SHAPE_PAIR).values()))
        for grid in GRIDS:
            base=flags(grid,54) | {LAYOUT:"0",GLOBAL:"aosoa32"}
            self.assertIsNone(read_shape(grid,base))
            for bx,by,k in (SHAPES | SHAPE_PAIR).values():
                env=base | {BLOCK_FLAG:f"{bx}x{by}",OUTPUT_FLAG:str(k)}
                self.assertEqual(read_shape(grid,env),(bx,by,k))
                for change in ("REGISTER_LIFETIME=toggle","SHARED_FLUX_LAYOUT=toggle","GLOBAL_LAYOUT=soa"):
                    masks,layouts,plans=step_plan(grid,env,change)
                    self.assertEqual(plans["Current"],env)
                    self.assertEqual(read_shape(grid,plans["Trial"]),(bx,by,k))
                    spec=dict(plans={grid:plans},fixed_masks={grid:masks},fixed_layouts={grid:layouts},
                              fixed_globals={grid:{t:GLOBAL_NAMES.index(e[GLOBAL]) for t,e in plans.items()}},
                              fixed_shapes={grid:dict.fromkeys(plans,[bx,by,k])})
                    self.assertEqual(profile_matrix(spec)[grid],masks)
            for extra in ({BLOCK_FLAG:"16x8"},{OUTPUT_FLAG:"2"},
                          {BLOCK_FLAG:"16x8",OUTPUT_FLAG:"4"},{BLOCK_FLAG:"16x4",OUTPUT_FLAG:"1"},
                          {BLOCK_FLAG:"8x8",OUTPUT_FLAG:1},{BLOCK_FLAG:"32x32",OUTPUT_FLAG:"1"}):
                with self.assertRaises(ValueError):
                    read_mask(grid,base | extra)
            with self.assertRaises(ValueError):
                read_mask(grid,flags(grid,54) | {BLOCK_FLAG:"16x8",OUTPUT_FLAG:"2"})

    def test_padding_sweep(self):
        grids={}
        for g,(m,l,s,t) in zip(GRIDS,((54,0,2,"B16x16"),(26,3,2,"B8x32"),(58,0,1,"B8x32"))):
            grids[g]={"winner":t,"env":flags(g,m) | {LAYOUT:str(l),GLOBAL:GLOBAL_NAMES[s],
                      BLOCK_FLAG:t[1:],OUTPUT_FLAG:"1"}}
        with patch("run_fixed_layout.load",return_value={"device":{},"grids":grids}):
            spec=layout_design(Path("parent"),1701,padding=True)
        self.assertEqual(profile_matrix(spec),spec["fixed_masks"])
        self.assertEqual(len(PADS),16)
        for grid,plans in spec["plans"].items():
            parent=grids[grid]["env"]
            self.assertEqual(tuple(plans),tuple(PADS))
            for tag,env in plans.items():
                s,f=PADS[tag]
                self.assertEqual(env,parent | {STATE_PAD:str(s),FLUX_PAD:str(f)})
                _,_,inherited=step_plan(grid,env,"REGISTER_LIFETIME=toggle")
                self.assertEqual(inherited["Current"],env)
                self.assertEqual([inherited["Trial"][k] for k in (STATE_PAD,FLUX_PAD)],[str(s),str(f)])
            for bad in ({STATE_PAD:"1"},{FLUX_PAD:"0"},{STATE_PAD:"3",FLUX_PAD:"0"}):
                with self.assertRaises(ValueError):
                    read_mask(grid,parent | bad)
            for key,flag in (("SHARED_STATE_PAD",STATE_PAD),("SHARED_FLUX_PAD",FLUX_PAD)):
                mm,ll,pair=step_plan(grid,plans["S1F2"],key+"=toggle")
                self.assertEqual(pair["Trial"],pair["Current"] | {flag:"0"})
                trial=dict(plans={grid:pair},fixed_masks={grid:mm},fixed_layouts={grid:ll},
                    fixed_globals={grid:dict.fromkeys(pair,GLOBAL_NAMES.index(parent[GLOBAL]))},
                    fixed_shapes={grid:dict.fromkeys(pair,list(read_shape(grid,parent)))},
                    fixed_pads={grid:{t:[int(e[STATE_PAD]),int(e[FLUX_PAD])] for t,e in pair.items()}})
                self.assertEqual(profile_matrix(trial)[grid],mm)
        spec["fixed_pads"]["256x256"]["S1F2"]=[2,2]
        with self.assertRaises(ValueError):
            profile_matrix(spec)

    def test_16x16_output_pair(self):
        grids={}
        for g,(m,l,s) in zip(GRIDS,((54,0,2),(26,3,2),(58,0,1))):
            grids[g]={"env":flags(g,m) | {LAYOUT:str(l),GLOBAL:GLOBAL_NAMES[s]}}
        with patch("run_fixed_layout.load",return_value={"device":{},"grids":grids}):
            spec=layout_design(Path("parent"),1701,shape_pair=True)
            full=layout_design(Path("parent"),1701,shape=True)
        self.assertEqual(tuple(SHAPE_PAIR.values()),((16,16,1),(16,16,2)))
        self.assertEqual(profile_matrix(spec),spec["fixed_masks"])
        self.assertEqual(profile_matrix(full),full["fixed_masks"])
        for grid,plans in spec["plans"].items():
            self.assertEqual(tuple(plans),tuple(SHAPE_PAIR))
            self.assertEqual(plans["B16x16K2"],plans["B16x16"] | {OUTPUT_FLAG:"2"})
            self.assertEqual(plans["B16x16"],full["plans"][grid]["B16x16"])
        with self.assertRaises(ValueError):
            profile_matrix(spec | {"shape_pair":False})
        row={"Grid Size":"(38, 19, 1)","Block Size":"(16, 16, 1)"}
        check_launch(row,"600x600",[16,16,2])
        with self.assertRaises(ValueError):
            check_launch(row,"600x600",[16,16,1])

    def test_shape_preview(self):
        grids={}
        for grid,(mask,layout,fmt,tag) in zip(GRIDS,((54,0,2,"K2"),(26,3,2,"B32x4"),(58,0,1,"K4"))):
            bx,by,k=SHAPES[tag]
            env=flags(grid,mask) | {LAYOUT:str(layout),GLOBAL:GLOBAL_NAMES[fmt],
                                    BLOCK_FLAG:f"{bx}x{by}",OUTPUT_FLAG:str(k)}
            grids[grid]={"winner":tag,"env":env}
        for change in ([],["--change","REGISTER_LIFETIME=toggle"]):
            output=StringIO()
            with patch("run_fixed_step.load",return_value={"device":{},"grids":grids}),redirect_stdout(output):
                main(["--previous","mock-a10",*change])
            spec=json.loads(output.getvalue())
            for grid,arms in spec["plans"].items():
                self.assertEqual(arms["Current"],grids[grid]["env"])
                self.assertEqual(set(arms),{"Current","Trial"} if change else {"Current"})
                shape=SHAPES[grids[grid]["winner"]]
                self.assertEqual(spec["fixed_shapes"][grid],dict.fromkeys(arms,list(shape)))
                for env in arms.values():
                    self.assertEqual(read_shape(grid,env),shape)

    def test_block_change(self):
        blocks=[f"{bx}x{by}" for bx,by,k in SHAPES.values() if k==1]
        self.assertEqual(len(blocks),7)
        for grid in GRIDS:
            base=flags(grid,54) | {LAYOUT:"0",GLOBAL:"aosoa32"}
            for bx,by,k in SHAPES.values():
                env=base | {BLOCK_FLAG:f"{bx}x{by}",OUTPUT_FLAG:str(k)}
                for target in [*blocks,"16x4","64x1","K2"]:
                    change="BLOCK_SHAPE="+target
                    if k!=1 or target not in blocks or env[BLOCK_FLAG]==target:
                        with self.assertRaises(ValueError):
                            step_plan(grid,env,change)
                        continue
                    mm,ll,plans=step_plan(grid,env,change)
                    self.assertEqual(plans["Current"],env)
                    self.assertEqual(plans["Trial"],env | {BLOCK_FLAG:target})
                    spec=dict(plans={grid:plans},fixed_masks={grid:mm},fixed_layouts={grid:ll},
                              fixed_globals={grid:dict.fromkeys(plans,2)},
                              fixed_shapes={grid:{t:list(read_shape(grid,e)) for t,e in plans.items()}})
                    self.assertEqual(profile_matrix(spec)[grid],mm)
            # Pre-A10 global winners have an implicit 16x16, K=1 parent.
            _,_,legacy=step_plan(grid,base,"FP_OPT_BLOCK_SHAPE=8x8")
            self.assertEqual(legacy["Current"],base | {BLOCK_FLAG:"16x16",OUTPUT_FLAG:"1"})
            self.assertEqual(legacy["Trial"],base | {BLOCK_FLAG:"8x8",OUTPUT_FLAG:"1"})

    def test_global_inheritance(self):
        for grid in GRIDS:
            for source in GLOBAL_NAMES:
                env=flags(grid,54) | {LAYOUT:"0",GLOBAL:source}
                for target in GLOBAL_NAMES:
                    change="GLOBAL_LAYOUT="+target
                    if target==source:
                        with self.assertRaises(ValueError):
                            step_plan(grid,env,change)
                        continue
                    mm,ll,group=step_plan(grid,env,change)
                    self.assertEqual(group["Current"],env)
                    self.assertEqual(group["Trial"],env | {GLOBAL:target})
                    gg={t:GLOBAL_NAMES.index(e[GLOBAL]) for t,e in group.items()}
                    profile_matrix(dict(plans={grid:group},fixed_masks={grid:mm},fixed_layouts={grid:ll},
                                        fixed_globals={grid:gg}))
                    name=f"{NAME}<true,54,0,{gg['Trial']}>"
                    check_kernel(name,"Trial",54,0,gg["Trial"])
                    with self.assertRaises(ValueError):
                        check_kernel(name,"Trial",54,0,gg["Current"])


if __name__ == "__main__":
    unittest.main()
