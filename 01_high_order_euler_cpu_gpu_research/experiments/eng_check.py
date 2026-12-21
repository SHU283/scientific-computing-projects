"""FP64 field/trajectory acceptance gates for the WENO-3 ablations."""
import hashlib
import math
import struct
import sys

VARIABLES = ("rho","mx","my","energy","u","v","pressure")
CONSERVED = VARIABLES[:4]
EPS = sys.float_info.epsilon
CONSTANT = struct.pack("=dddd", 1., .25, -.125, 2.5390625)


def cells(raw):
    for rho,mx,my,e in struct.iter_unpack("=dddd", raw):
        if not all(map(math.isfinite, (rho,mx,my,e))) or rho <= 0:
            raise ValueError("Nonfinite state or nonpositive raw density")
        u,v = mx/rho, my/rho
        p = (1.4-1.)*(e-0.5*rho*(u*u+v*v))
        if not all(map(math.isfinite, (u,v,p))) or p <= 0:
            raise ValueError("Nonfinite velocity or nonpositive raw pressure")
        yield rho,mx,my,e,u,v,p


def totals(raw):
    # Integration over the unit square, not unscaled sums over grid points.
    q = memoryview(raw).cast("d")
    return [math.fsum(q[i::4])/(len(q)//4) for i in range(4)]


def history(trace, steps, stop):
    if steps <= 0 or len(trace) != steps:
        raise ValueError("Missing steps in CFL trajectory")
    result = []
    previous = 0.
    for step,row in enumerate(trace,1):
        values = tuple(float(row[k]) for k in ("mx","my","dt","time"))
        if (int(row["step"]) != step or not all(math.isfinite(x) and x > 0 for x in values)
                or values[3] != previous + values[2] or values[3] <= previous):
            raise ValueError(f"Nonphysical step or commit mismatch at step {step}")
        previous = values[3]
        result.append(values)
    if previous != stop:
        raise ValueError(f"Unexpected final time {previous}, expected {stop}")
    return result


class Reference:
    def __init__(self, raw, trace, initial, case):
        if len(raw) != len(initial) or len(raw) % 32 or not raw:
            raise ValueError("Incomplete state")
        self.raw, self.trace = raw, trace
        self.case = case
        self.initial = totals(initial)
        self.periodic = case in ("constant","gaussian_advection_2d")
        self.summary = None
        self.zero = {f"{k}_{metric}":0.0 for k in VARIABLES for metric in ("l1","l2","linf")}

    def compare(self, raw, trace, env, contraction_control=False):
        n = len(self.raw)//32
        if len(raw) != n*32 or len(trace) != len(self.trace):
            raise ValueError("State size or step count differs from B1")
        same = raw == self.raw
        rounded = any(env.get("FP_OPT_"+key+"_RECIPROCAL")=="1" for key in ("WENO","HLLC"))
        # Predeclared scaled roundoff budget per accepted step. Strict kernels stay bitwise.
        approximate = rounded or contraction_control
        budget = 512 * EPS * len(trace) if approximate else 0.
        row = dict(state_sha256=hashlib.sha256(raw).hexdigest(), bitwise_state=same,
                   bitwise_trace=trace==self.trace, comparison="reciprocal" if rounded else
                   "controlled_contraction" if contraction_control else "bitwise",
                   tolerance=budget)
        worst = 0.
        for i,name in enumerate(("mx","my","dt","time")):
            row[f"trace_{name}_linf"] = max(abs(a[i]-b[i]) for a,b in zip(trace,self.trace))
            worst = max(worst,max(abs(a[i]-b[i])/max(1.,abs(b[i])) for a,b in zip(trace,self.trace)))
        if same and self.summary is not None:
            row.update(self.summary)
        else:
            metrics = dict(self.zero)
            mins = [math.inf,math.inf]
            if same:
                for q in cells(raw):
                    mins[0] = min(mins[0],q[0])
                    mins[1] = min(mins[1],q[6])
            else:
                l1,l2,linf = [0.]*7,[0.]*7,[0.]*7
                for q,r in zip(cells(raw),cells(self.raw)):
                    mins[0] = min(mins[0],q[0])
                    mins[1] = min(mins[1],q[6])
                    for i,(a,b) in enumerate(zip(q,r)):
                        diff = abs(a-b)
                        l1[i] += diff
                        l2[i] += diff*diff
                        linf[i] = max(linf[i],diff)
                        worst = max(worst,diff/max(1.,abs(b)))
                for i,k in enumerate(VARIABLES):
                    metrics[k+"_l1"], metrics[k+"_l2"], metrics[k+"_linf"] = l1[i]/n,math.sqrt(l2[i]/n),linf[i]
            metrics.update(min_rho=mins[0],min_raw_pressure=mins[1],finite=True)
            for k,start,end in zip(CONSERVED,self.initial,totals(raw)):
                metrics[k+"_integral"] = end
                metrics[k+"_change"] = end-start
            row.update(metrics)
            if same:
                self.summary = metrics
        conserved = all(abs(row[k+"_change"]) <= 128*EPS*len(trace)*max(1.,abs(x))
                        for k,x in zip(CONSERVED,self.initial))
        row["periodic_conservation"] = conserved if self.periodic else "N/A"
        constant_ok = self.case != "constant" or raw == CONSTANT*n
        accepted = worst <= budget if approximate else same and row["bitwise_trace"]
        row.update(max_scaled_error=worst,correctness_pass=accepted and constant_ok and
                   (not self.periodic or conserved))
        return row
