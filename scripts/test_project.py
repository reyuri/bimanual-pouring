"""Hardware-free regression tests, including adversarial boundary cases."""
import unittest
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

import control_core as control
import servo_lag
from policy_core import PourStall, prepare, prefetch_lead_s
from reproduce import ROOT, attempts_report, checkpoint_report, compare, loop_report, pour_stats, robustness_report, rollout_report, rows, tracking_report
from validation_baseline import hold_errors, sample_indices


class StreamingTests(unittest.TestCase):
    def test_position_coverage(self):
        report = robustness_report()
        self.assertEqual(report["start_span_mm"], dict(lx=113.8, ly=82.8, rx=122.6, ry=92.4))
        self.assertEqual(report["correction_range_mm"]["recovery_grasp"], [16.6, 23.9])
        self.assertEqual(report["correction_range_mm"]["recovery_pour_align"], [28.5, 53.5])

    def test_recovery_and_inference(self):
        report = robustness_report()
        self.assertEqual(report["mean_inference_ms_range"], [117.0, 118.3])
        self.assertEqual((report["direction_agreements"], report["direction_pairs"]), (24, 40))
        self.assertEqual(report["plan"], dict(points=49, duration_s=12.8814, start_deg=109.553, end_deg=0))

    def test_prefetch_window(self):
        self.assertAlmostEqual(prefetch_lead_s([]), .150)
        self.assertAlmostEqual(prefetch_lead_s([500, 122, 124, 126, 128, 130]), .151)
        with self.assertRaises(ValueError):
            prefetch_lead_s([120, float("nan")])

    def test_selection_and_collection(self):
        self.assertEqual(attempts_report()["by_direction"]["left_to_right"]["recovery_grasp"], 12)
        self.assertEqual(compare()["pilot_relative_vs_absolute_pct"]["arm_mae_k0"], -53.05)
        self.assertEqual(compare()["throughput_gain_pct"], 81.07)
        self.assertEqual(compare()["8k_vs_10k_pct"]["gripper_trans_mae"], -28.47)


class PerceptionTests(unittest.TestCase):
    def test_front_wall_and_outliers(self):
        cloud = np.column_stack([np.full(100, .462), np.linspace(-.02, .02, 100),
                                 np.linspace(.03, .14, 100)])
        cloud = np.vstack([cloud, [[2., 2., .08]] * 8])
        self.assertAlmostEqual(control.cup_xy(cloud, [0., 0.], 0.)[0], .500, places=3)
        with self.assertRaises(ValueError):
            control.cup_xy(cloud[:30], [0., 0.], 0.)

    def test_splice(self):
        a, b = np.zeros(14), np.ones(14)
        for t, y in [(-1, a), (0, a), (.06, .5*b), (.12, b), (.3, b)]:
            np.testing.assert_allclose(control.splice(a, b, t), y)
        with self.assertRaises(ValueError):
            control.splice(a, b, .05, 0)

    def test_depth_debounce(self):
        guard = control.PocketGuard(.064)
        self.assertFalse(guard.update(1, .063))
        self.assertFalse(guard.update(1, .063))  # duplicate exposure
        self.assertFalse(guard.update(2, None))
        self.assertFalse(guard.update(3, .064))
        self.assertTrue(guard.update(4, .062))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.bounds = np.tile([-1., 1.], (2, 7, 1))
        self.s = np.zeros(16)

    def test_blend_respects_grippers_and_alignment(self):
        old = np.zeros((20,16))
        old[:6] = 10
        new = np.ones((20,16))
        path, mixed = prepare(self.s, new, self.bounds, old)
        np.testing.assert_allclose(mixed[:4, 0], [.25, .5, .75, 1.])
        np.testing.assert_array_equal(mixed[:, [7, 15]], 1.)
        self.assertEqual(path.shape, (7, 2, 7))
        self.assertLessEqual(np.max(np.abs(np.diff(path, axis=0))), .080001)

    def test_independent_direction_preserving_limits(self):
        goal = np.zeros((1, 16))
        goal[0, [0,1,8]] = [2, .5, .01]
        path, _ = prepare(self.s, goal, self.bounds, previous=np.zeros((3,16)))
        np.testing.assert_allclose(path[-1, 0, :2], [.08, .04])
        self.assertEqual(path[-1, 1, 0], .01)
        goal[0, 0] = np.nan
        with self.assertRaises(ValueError):
            prepare(self.s, goal, self.bounds)

    def test_out_and_back_is_not_stall(self):
        guard = PourStall()
        for x in [0, .1, .1, .1, 0, 0]:
            self.assertFalse(guard.observe(np.full(14, x), True, 90))
        guard.observe(np.zeros(14), False, 90)
        for i in range(12):
            self.assertEqual(guard.observe(np.zeros(14), True, 90), i == 5)

    def test_no_cross_episode_target(self):
        ep = np.repeat([0, 1], 3)
        q = np.zeros((6, 16))
        q[3:, :] = 1
        ids, window = sample_indices(ep, q)
        self.assertEqual(window, 0)
        err = hold_errors(ep, q, q, np.arange(6), 1)
        self.assertEqual(err.shape, (4,14))
        self.assertEqual(err.max(), 0)


class EvidenceTests(unittest.TestCase):
    def test_collection_and_replans(self):
        report = attempts_report()
        self.assertEqual((report["attempts"], report["accepted"]), (164, 151))
        _, trace = tracking_report()
        self.assertEqual(len(trace["shift_to_splice_ms"]), 3)
        self.assertAlmostEqual(trace["net_mm"], 103.7, places=1)

    def test_axis_errors_and_corruption(self):
        data = [r for r in rows("pour.csv") if r["run"] == "0.25"]
        stats = pour_stats(data)
        self.assertEqual(round(stats["peak_rad"], 4), .0892)
        self.assertEqual(stats["untrimmed_peak_rad"], stats["peak_rad"])
        data[22]["L1_urad"] = "1200000"
        with self.assertRaises(ValueError):
            pour_stats(data)

    def test_logged_tradeoffs(self):
        report = rollout_report()
        self.assertEqual(report["end_states"], Counter(stall_stop=6, home=3, soft_place_plan_error=1))
        self.assertEqual(report["requests"], 83)
        self.assertEqual(compare()["S2_vs_S1_pct"]["arm_mae_k5"], -6.92)
        self.assertGreater(compare()["S2_vs_S1_pct"]["gripper_trans_mae"], 0)


class ServoTests(unittest.TestCase):
    def test_known_delay_is_recovered(self):
        t = np.arange(0, 12, .01)
        command = np.sin(.6*t)
        lag, residual = servo_lag.fit(t, command, np.interp(t-.25, t, command))
        self.assertAlmostEqual(lag, .25, places=3)
        self.assertLess(residual, 1e-6)

    def test_delay_and_first_order_lag_are_separated(self):
        t = np.arange(0, 6, .01)
        command = .25*np.minimum(t, 3)
        rms, delay, tau = servo_lag.split(t, command, servo_lag.follow(t, command, .1, .24))["both"]
        self.assertLess(rms, 1e-9)
        self.assertAlmostEqual(delay, .1)
        self.assertAlmostEqual(tau, .24)

    def test_mixed_model_fits_best(self):
        for run in servo_lag.RUNS:
            m = servo_lag.split(*servo_lag.load(run))
            self.assertLess(m["both"][0], .95*min(m["delay"][0], m["lag"][0]))
            self.assertTrue(.08 <= m["both"][1] <= .14 and .2 <= m["both"][2] <= .26)

    def test_shift_explains_the_error(self):
        runs, line = servo_lag.table()
        for r in runs:
            self.assertTrue(320 <= r["lag_ms"] <= 346)
            self.assertLess(r["aligned_rms_rad"], .08*r["raw_rms_rad"])
        self.assertGreater(line["r2"], .99)

    def test_web_telemetry_is_current(self):
        self.assertEqual((ROOT / "telemetry.js").read_text(encoding="utf8"), servo_lag.pack())


class ExtendedEvidenceTests(unittest.TestCase):
    def test_loop_and_checkpoint_tables(self):
        self.assertEqual(loop_report(), dict(ticks=45759, p99_ms=10.181, max_ms=10.282))
        report = checkpoint_report()
        self.assertEqual((report["configurations"], report["out_of_memory"], report["nested_forwards"]), (9, 3, 3))
        self.assertEqual((report["nested_s"], report["best_s"]), (4.314, 2.662))

    def test_pages_and_figures(self):
        for page, lang in (("README.md", "zh"), ("README.en.md", "en")):
            text = (ROOT / page).read_text(encoding="utf8")
            for name in ("system", "control", "servo", "positions", "selection", "training", "latency"):
                for theme in ("light", "dark"):
                    path = f"results/fig/{name}.{lang}.{theme}.svg"
                    self.assertIn(path, text)
                    self.assertTrue((ROOT / path).is_file())


class CompiledCoreTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "g++ not installed")
    def test_stream_core(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "stream_test.exe"
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-static", "-o", str(exe),
                            str(ROOT / "control/stream_test.cpp")], check=True)
            out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
        self.assertIn("reaches 1.50 rad", out)


class TorchTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed")
        for folder in ("inference", "training"):
            if str(ROOT / folder) not in sys.path:
                sys.path.insert(0, str(ROOT / folder))

    def test_cached_prefix_is_exact(self):
        import two_graph
        result = two_graph.compare(4, prefix_tokens=32, repeats=1)
        self.assertEqual((result[False][1]["prefix"], result[True][1]["prefix"]), (4, 1))
        self.assertLess((result[False][0]-result[True][0]).abs().max().item(), 1e-12)

    def test_nested_checkpointing_runs_three_times(self):
        import nested_checkpoint as demo
        _, reference = demo.run(0, False)
        for inner, outer, expected in ((18, True, [3, 3]), (18, False, [2, 2]), (14, False, [2, 1]), (0, False, [1, 1])):
            counts, gradient = demo.run(inner, outer)
            self.assertEqual(counts, expected)
            self.assertLess((gradient-reference).abs().max().item(), 1e-12)


if __name__ == "__main__":
    unittest.main()
