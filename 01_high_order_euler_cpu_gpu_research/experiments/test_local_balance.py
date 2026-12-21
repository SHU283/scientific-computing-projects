"""CPU regression tests for the FP64 cutoff and padded face-loop policies."""
import math
import unittest
from fractions import Fraction
from pathlib import Path
import re

SRC = Path(__file__).resolve().parents[1]/"src"/"backends"


class BalanceTest(unittest.TestCase):
    def test_unit_cutoff(self):
        spatial = (SRC/"weno3"/"spatial.cuh").read_text(encoding="utf8")
        weights = (SRC/"common"/"weno_weights.cuh").read_text(encoding="utf8")
        cutoff = float.fromhex(re.search(r"kWenoUnitCutoff = ([^;]+);", spatial)[1])
        eps = float(re.search(r"kWenoEps = ([^;]+);", weights)[1])
        self.assertEqual(cutoff, 2.0**-47)
        # One representable step above the largest possible rounded ratio.
        # Nonnegative beta guarantees a denominator no smaller than eps.
        r = math.nextafter(cutoff/eps, math.inf)
        self.assertLess(Fraction(r)**2, Fraction(1,2**53))
        self.assertEqual(1.0 + r*r, 1.0)
        for beta in [0., math.ulp(0.), 1e-30, 1e-6, 1., 1e200, 1e308]:
            for tau in [0., math.ulp(0.), math.nextafter(cutoff,0.), cutoff]:
                for d in [1/3, 2/3]:
                    q = tau/(eps+beta)
                    self.assertEqual(d*(1+q*q),d)
        # Extending the guard indiscriminately can change the rounded result.
        self.assertGreater(1.0 + (2*cutoff/eps)**2, 1.0)

    def test_face_coverage(self):
        for bx,by,state_pad,flux_pad in [(16,16,0,0),(8,32,2,1),(8,32,1,0)]:
            pitch = bx+4+state_pad
            for x in [True, False]:
                cols, rows = bx+int(x), by+int(not x)
                stride = 1 if x else pitch
                for w in range(1,bx+1):
                    for h in range(1,by+1):
                        required = {j*(cols+flux_pad)+i: (j*cols+i)%256
                                    for j in range(h+int(not x)) for i in range(w+int(x))}
                        # P may compute extra faces but must never access a
                        # state outside the preloaded tile, even on the tail.
                        whole = {}
                        for lane in range(256):
                            for f in range(lane,cols*rows,256):
                                j,i = divmod(f,cols)
                                cell = 2*pitch+2+j*pitch+i-stride
                                self.assertGreaterEqual(cell-stride,0)
                                self.assertLess(cell+2*stride,(by+4)*pitch)
                                self.assertLess((cell+2*stride)%pitch,bx+4)
                                whole[f+j*flux_pad] = lane
                        self.assertEqual(len(whole),cols*rows)
                        self.assertTrue(required.items() <= whole.items())


if __name__ == "__main__":
    unittest.main()
