"""Offline regression checks for the dedicated Q/K stage and step experiments."""
import unittest
from pathlib import Path
from unittest.mock import patch

import profile_a11_review as profile
from run_a11_review import PREFIX, check_timing_env, fusion_group, step_io_group


class FixedProtocol(unittest.TestCase):
    def test_one_change_per_arm(self):
        for grid, winner in (("256x256", "F"), ("600x600", "R"), ("1024x1024", "V")):
            base = {"FP_WENO3_LAUNCH": "stream"}
            stages = fusion_group(grid, base)
            self.assertEqual(stages["F"], stages["R"] | {PREFIX+"STAGE":"1"})
            self.assertEqual(stages["V"], stages["R"] | {PREFIX+"STAGE":"2"})
            io = step_io_group(grid, base)
            self.assertEqual(io["B"], base)
            self.assertEqual(io["R"], stages[winner])
            self.assertEqual(profile.IO_PARENTS[grid], winner)
            for i, arm in enumerate("PDJ", 1):
                self.assertEqual(io[arm], io["R"] | {PREFIX+"IO":str(i)})
                self.assertEqual(profile.IO_POLICIES[arm], i)
            check_timing_env(io)
            io["J"]["FP_CUDA_CFL_PROFILE"] = "1"
            with self.assertRaises(ValueError):
                check_timing_env(io)

    def test_nsight_step_counts(self):
        for grid, steps in (("256x256", 28), ("600x600", 65), ("1024x1024", 111)):
            for policy in range(4):
                n = int(grid.split("x")[0])
                transfers = (1 if policy & 1 else 2) * steps
                waits = 0 if policy & 2 else steps
                report = dict(runtime=[dict(api="cudaMemsetAsync_v3020", calls=transfers),
                                       dict(api="cudaMemcpy_v3020", calls=transfers+3)],
                              MEMCPY=dict(records=transfers+3), MEMSET=dict(records=transfers+1),
                              copy_kind=[dict(kind=2, bytes=32*n*n+16*steps+4)])
                if waits:
                    report["runtime"].append(dict(api="cudaStreamSynchronize_v3020",calls=waits))
                with patch.object(profile, "load", return_value=report):
                    counts = profile.check_step_io(Path("."), grid, policy)
                    self.assertEqual(counts["nsys_stream_sync_calls"], waits)
                    for wrong in set(range(4)) - {policy}:
                        with self.assertRaises(ValueError):
                            profile.check_step_io(Path("."), grid, wrong)
                    report["copy_kind"][0]["bytes"] -= 8
                    with self.assertRaises(ValueError):
                        profile.check_step_io(Path("."), grid, policy)


if __name__ == "__main__":
    unittest.main()
