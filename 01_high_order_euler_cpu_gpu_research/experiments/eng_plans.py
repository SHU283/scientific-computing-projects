"""Small, explicit factor designs. All comparisons carry a measured parent."""
import json
import re
from pathlib import Path

B1 = dict(FP_WENO3_TILE="faces", FP_WENO3_LAUNCH="stream", FP_WENO_FUSE_RK="0",
          FP_CUDA_CFL_MODE="stride_atomic", FP_CUDA_CFL_ATOMIC="cas",
          FP_CUDA_CFL_THREADS="256")
ENGINE = dict(FP_OPT_ENGINE="1")
FUSE = dict(FP_WENO_FUSE_RK="1")
SHAPES = ("16x16", "8x8", "16x8", "32x4", "32x8", "8x32", "32x16")
ARITH = ("WENO_FACE_REUSE", "WENO_RECIPROCAL", "HLLC_PRIMITIVE_REUSE",
         "HLLC_RECIPROCAL", "HLLC_LAZY_BRANCH", "HLLC_DIRECTION_TEMPLATE")
ALLOWED_KEYS = set(B1) | {"FP_CUDA_CFL_BLOCKS"} | {"FP_OPT_"+k for k in ARITH + (
    "ENGINE","WENO_CELL_REUSE","REGISTER_LIFETIME","GLOBAL_LAYOUT","AOSOA_WIDTH",
    "SHARED_STATE_LAYOUT","SHARED_FLUX_LAYOUT","SHARED_STATE_PAD","SHARED_FLUX_PAD",
    "BLOCK_SHAPE","OUTPUTS_PER_THREAD","FLUX_REUSE","INTERIOR_FAST_PATH",
    "SKIP_HALO_CORNERS","VECTOR_LOAD","ASYNC_COPY","RK_DEEP_FUSION","RK_INPLACE_FINAL",
    "CFL_FUSION","TIMESTEP","GRAPH","GRAPH_BATCH_STEPS","TEMPORAL")}


def opt(**values):
    return {"FP_OPT_" + k: str(v) for k, v in values.items()}


def design(groups):
    plan = {}
    def add(name, parent, changes, label=None, build=None):
        if name in plan or not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", name):
            raise ValueError("Duplicate or unsafe id: " + name)
        ref = plan[parent] if parent else dict(env={}, build="main")
        if not isinstance(changes, dict) or not all(k.startswith("FP_") for k in changes):
            raise ValueError("Configurations must map FP_ keys to values")
        env = ref["env"] | {k: str(v) for k, v in changes.items() if v is not None}
        for k,v in changes.items():
            if v is None:
                env.pop(k, None)
        plan[name] = dict(parent=parent, env=env, optimization=label or name,
                          build=build or ref["build"])
    add("B1", None, B1, "V5 CAS · faces · split · stream")
    add("E0", "B1", ENGINE, "Experimental dispatch control")
    if groups.legacy_exe:
        add("B0", None, dict(FP_CUDA_BLOCK_CFL="0", FP_WENO3_TILE="off",
                             FP_WENO3_LAUNCH="baseline", FP_WENO_FUSE_RK="0"),
            "Archived legacy source", "legacy")
        plan["B0"]["parent"] = "B1"
    suite = groups.suite
    if suite in ("single", "quick", "interaction", "all", "convergence"):
        for name,key in zip(("A01", "A02", "A03", "A04", "A05", "A05dir"), ARITH):
            add(name, "E0", opt(**{key:1}), key)
        for name,changes in {
            "A06": opt(REGISTER_LIFETIME=1), "A07s": opt(SHARED_STATE_LAYOUT="soa"),
            "A07f": opt(SHARED_FLUX_LAYOUT="soa"), "A10": opt(BLOCK_SHAPE="32x8"),
            "A11": opt(SHARED_STATE_PAD=1), "A11f": opt(SHARED_FLUX_PAD=1),
            "A12": opt(INTERIOR_FAST_PATH=1), "A12c": opt(SKIP_HALO_CORNERS=1),
            "A12v": opt(VECTOR_LOAD=1), "F1": opt(FLUX_REUSE="reuse_buffer"),
            "IP": opt(RK_INPLACE_FINAL=1), "EF": FUSE,
        }.items():
            add(name, "E0", changes, ", ".join(changes.keys()))
        add("A07","A07s",opt(SHARED_FLUX_LAYOUT="soa"))
        add("A08","A07",opt(GLOBAL_LAYOUT="soa"))
        add("A09","A07",opt(GLOBAL_LAYOUT="aosoa", AOSOA_WIDTH=32))
        add("F2","A10",opt(FLUX_REUSE="warp_hybrid"))
        add("F3","F2",opt(FLUX_REUSE="cell_centric", WENO_CELL_REUSE=1))
        add("RK","B1",FUSE,"Original fused kernel")
        add("RKgraph","B1",{"FP_WENO3_LAUNCH":"graph"})
        add("A13","EF",opt(RK_DEEP_FUSION=1))
        add("FIP","EF",opt(RK_INPLACE_FINAL=1))
        add("T1","FIP",opt(TIMESTEP="device_dt"))
        add("T2","T1",opt(TIMESTEP="device_batch",GRAPH_BATCH_STEPS=8))
        add("Full","T1",opt(TIMESTEP="device_graph",GRAPH="full_step"))
        add("Batch","Full",opt(GRAPH="batched", GRAPH_BATCH_STEPS=8))
        add("T3","Full",opt(GRAPH="conditional"))
        add("CF1","EF",opt(CFL_FUSION="atomic"))
        add("CF2","EF",opt(CFL_FUSION="two_stage"))
        for i in (1,2):
            add("TB"+str(i),"EF",opt(TEMPORAL=i))
        for shape in SHAPES[1:]:
            if shape != "32x8":
                add("Shape"+shape,"E0",opt(BLOCK_SHAPE=shape))
        for factor in (2,4):
            add(f"Output{factor}","E0",opt(BLOCK_SHAPE=f"16x{16//factor}",OUTPUTS_PER_THREAD=factor))
        if suite in ("interaction","all"):
            add("Global","E0",opt(GLOBAL_LAYOUT="soa"))
            add("PadSoA","A07s",opt(SHARED_STATE_PAD=1))
            add("F132","A10",opt(FLUX_REUSE="reuse_buffer"))
            add("CFT1","T1",opt(CFL_FUSION="atomic"))
            add("CFGraph","Full",opt(CFL_FUSION="atomic"))
            add("CFDeep","A13",opt(CFL_FUSION="atomic"))
            add("BatchDt","T2",opt(TIMESTEP="device_graph",GRAPH="batched"))
            add("TB0Face","EF",opt(WENO_FACE_REUSE=1))
            for i in (1,2):
                add(f"TB{i}Face",f"TB{i}",opt(WENO_FACE_REUSE=1))
            for parent in ("A01","A03","EF"):
                add(parent+"Life",parent,opt(REGISTER_LIFETIME=1))
    if suite in ("all","cumulative"):
        chain = [opt(WENO_FACE_REUSE=1), opt(HLLC_PRIMITIVE_REUSE=1),
                 opt(INTERIOR_FAST_PATH=1), opt(SHARED_STATE_LAYOUT="soa",SHARED_FLUX_LAYOUT="soa"),
                 opt(BLOCK_SHAPE="32x8"), opt(FLUX_REUSE="warp_hybrid"), FUSE,
                 opt(RK_INPLACE_FINAL=1), opt(TIMESTEP="device_dt"),
                 opt(CFL_FUSION="atomic"), opt(TIMESTEP="device_graph",GRAPH="full_step")]
        parent = "E0"
        for i,change in enumerate(chain, 1):
            key=f"C{i:02}"
            add(key,parent,change,", ".join(change))
            parent = key
    if suite in ("loo","all"):
        if "EF" not in plan:
            add("EF", "E0", FUSE)
        base=opt(WENO_FACE_REUSE=1,HLLC_PRIMITIVE_REUSE=1,HLLC_LAZY_BRANCH=1,
                 SHARED_STATE_LAYOUT="soa", SHARED_FLUX_LAYOUT="soa",
                 REGISTER_LIFETIME=1,INTERIOR_FAST_PATH=1,RK_DEEP_FUSION=1,
                 RK_INPLACE_FINAL=1,CFL_FUSION="atomic")
        add("L00","EF",base,"Example complete compatible combination")
        for i,key in enumerate(base,1):
            add(f"L{i:02}","L00",{key:None},"remove "+key)
    if groups.plan:
        for row in json.loads(Path(groups.plan).read_text(encoding="utf-8")):
            invalid = set(row["env"]) - ALLOWED_KEYS
            if invalid or row["parent"] not in plan or row["parent"]=="B0" or row.get("build")=="legacy":
                raise ValueError(f"Custom designs require a measured current parent and valid optimization keys. Invalid: {invalid}")
            add(row["id"], row["parent"], row["env"], row.get("optimization"), row.get("build"))
    if groups.reg_build_dir:
        for i in range(len(groups.reg_build_dir)):
            for name in ("E0","A01","A03","EF"):
                if name in plan:
                    add(f"Reg{i}_{name}",name,{},f"Alternate compile {i} vs {name}",f"reg{i}")
    ids = groups.ids
    if not ids:
        if suite == "quick":
            ids = ["B1","E0","A01","A03","F2","T1","Batch"]
        elif suite == "convergence":
            ids = ["B1","E0","A02","A04"]
        elif suite == "interaction":
            ids = ["Global","A07","A08","A11","PadSoA","F1","F132","F2","CFT1",
                   "CFGraph","CFDeep","CF1","T2","BatchDt","TB0Face","TB1Face","TB2Face",
                   "RKgraph","A06","A01Life","A03Life","EFLife"]
            ids += [n for n in plan if n.startswith("Reg")]
        else:
            ids = [n for n in plan if n != "T3"]
        if groups.legacy_exe:
            ids += ["B0"]
    selected = {"B1"}
    for name in ids:
        while name and name not in selected:
            if name not in plan:
                raise ValueError("Unknown experiment ID in requested suite: "+name)
            selected.add(name)
            name = plan[name]["parent"]
    return {k:v for k,v in plan.items() if k in selected}
