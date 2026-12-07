import math
import unittest

from engines.shoulder_analysis import Settings, ShoulderAnalyzer, angle, select_primary_person


def person(left=90, right=None, confidence=1., curl=False, offset=0):
    right = left if right is None else right
    pts = [[540.+offset, 250., 1.] for _ in range(17)]
    for s, e, w, a, sign, x in ((5, 7, 9, left, -1, 440.), (6, 8, 10, right, 1, 640.)):
        t = math.radians(max(0., min(90., a-90.)))
        sx, sy = x+offset, 300.
        ex, ey = sx+sign*90*math.cos(t), sy-90*math.sin(t)
        # Mirror the wrist path; synthetic elbow interior angle equals a.
        phi = math.atan2(sy-ey, abs(sx-ex))-math.radians(a)
        wx, wy = ex-sign*90*math.cos(phi), ey+90*math.sin(phi)
        if curl: ey += 180; wy += 180
        pts[s], pts[e], pts[w] = [sx, sy, confidence], [ex, ey, confidence], [wx, wy, confidence]
    pts[11], pts[12] = [440.+offset, 560., 1.], [640.+offset, 560., 1.]
    return {"score": .95, "keypoints": pts, "bbox": [300+offset, 80, 780+offset, 700]}


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        self.a = ShoulderAnalyzer(Settings(smooth_tau_s=.001))
        self.a.set_active(True)
        self.t = 1.

    def feed(self, a=90, right=None, seconds=.5, **kwargs):
        for _ in range(round(seconds/.05)):
            self.t += .05
            result = self.a.update([person(a, right, **kwargs)], self.t)
        return result

    def ramp(self, start, end, seconds=2.4, **kwargs):
        steps = round(seconds/.05)
        for i in range(1, steps+1):
            self.feed(start+(end-start)*i/steps, seconds=.05, **kwargs)

    def cycle(self):
        self.feed(90, seconds=.8)
        self.ramp(90, 175)
        self.feed(175, seconds=.4)
        self.ramp(175, 90)
        return self.feed(90, seconds=.4)

    def test_geometry(self):
        for target in (65, 90, 120, 160, 175):
            pts = person(target)["keypoints"]
            self.assertAlmostEqual(angle(pts[5], pts[7], pts[9]), target)
            self.assertAlmostEqual(angle(pts[6], pts[8], pts[10]), target)

    def test_complete_cycles_and_rom(self):
        s = self.cycle()
        self.assertEqual(s["count"], 1)
        self.assertAlmostEqual(s["last_rep"]["left_rom_deg"], 85, delta=2)
        self.assertEqual(self.cycle()["count"], 2)

    def test_hold_at_top_does_not_double_count(self):
        self.feed(90, seconds=.8); self.ramp(90, 175)
        self.feed(175, seconds=3)
        self.assertEqual(len(self.a.reps), 0)
        self.ramp(175, 90); self.feed(90)
        self.assertEqual(len(self.a.reps), 1)

    def test_partial_motion_is_not_a_rep(self):
        self.feed(90, seconds=.8); self.ramp(90, 140)
        self.ramp(140, 90); self.feed(90)
        self.assertEqual(len(self.a.reps), 0)
        self.assertEqual(self.a.partial_count, 1)

    def test_curl_is_not_a_press(self):
        self.feed(90, seconds=.8, curl=True)
        self.ramp(90, 175, curl=True); self.ramp(175, 90, curl=True)
        self.assertEqual(len(self.a.reps), 0)
        self.assertEqual(self.a.phase, "setup")

    def test_keypoint_loss_cancels_unfinished_rep(self):
        self.feed(90, seconds=.8); self.ramp(90, 175)
        self.feed(175, seconds=.4, confidence=.1)
        self.feed(175); self.ramp(175, 90); self.feed(90)
        self.assertEqual(len(self.a.reps), 0)
        self.assertEqual(self.cycle()["count"], 1)

    def test_lower_score_distractor_does_not_interrupt_cycle(self):
        self.feed(90, seconds=.8); self.ramp(90, 175)
        self.t += .05
        distractor = person(90, offset=600)
        distractor["score"] = .5
        s = self.a.update([distractor, person(175)], self.t)
        self.assertEqual(s["signal"], "ok")
        self.assertEqual(s["phase"], "top")
        self.ramp(175, 90); self.feed(90)
        self.assertEqual(len(self.a.reps), 1)

    def test_winner_switch_cancels_unfinished_rep(self):
        self.feed(90, seconds=.8); self.ramp(90, 175)
        self.t += .05
        replacement = person(175, offset=600)
        replacement["score"] = .99
        s = self.a.update([person(175), replacement], self.t)
        self.assertEqual(s["signal"], "ok")
        self.assertEqual(s["phase"], "setup")
        self.feed(175, offset=600); self.ramp(175, 90, offset=600); self.feed(90, offset=600)
        self.assertEqual(len(self.a.reps), 0)

    def test_winner_is_independent_of_detection_order(self):
        high, low = person(175), person(90, offset=600)
        low["score"] = .4
        self.assertIs(select_primary_person([low, high]), high)
        self.assertIs(select_primary_person([high, low]), high)
        invalid = dict(low, score=float("nan"))
        self.assertIs(select_primary_person([invalid, high]), high)

    def test_low_quality_winner_does_not_fall_back_to_other_person(self):
        winner = person(175, confidence=.1)
        winner["score"] = .99
        s = self.a.update([person(90), winner], self.t)
        self.assertEqual(s["signal"], "low_confidence")
        self.assertEqual(s["count"], 0)

    def test_pause_cancels_cycle_and_resume_requires_setup(self):
        self.feed(90, seconds=.8); self.ramp(90, 175)
        self.a.set_active(False); self.ramp(175, 90)
        self.assertEqual(len(self.a.reps), 0)
        self.a.set_active(True)
        self.assertEqual(self.cycle()["count"], 1)

    def test_asymmetry_is_persistent_and_recorded(self):
        self.feed(90, seconds=.8); self.ramp(90, 140)
        s = self.feed(175, 135, seconds=.8)
        self.assertTrue(s["warnings"])
        self.feed(175, seconds=.4); self.ramp(175, 90); self.feed(90)
        self.assertIn("asymmetry", self.a.reps[0]["issue_codes"])

    def test_short_asymmetry_is_not_reported(self):
        self.feed(90, seconds=.8); self.ramp(90, 140)
        s = self.feed(175, 135, seconds=.1)
        self.assertFalse(s["warnings"])

    def test_timestamp_gap_cancels_cycle(self):
        self.feed(90, seconds=.8); self.ramp(90, 175)
        self.t += 3
        self.feed(175); self.ramp(175, 90); self.feed(90)
        self.assertEqual(len(self.a.reps), 0)

    def test_low_rom_flag(self):
        self.feed(110, seconds=.8); self.ramp(110, 160)
        self.feed(160); self.ramp(160, 110); self.feed(110)
        self.assertEqual(len(self.a.reps), 1)
        self.assertIn("low_rom", self.a.reps[0]["issue_codes"])

    def test_relaxed_top_counts_without_full_extension(self):
        self.feed(90, seconds=.8)
        self.ramp(90, 148, seconds=1.5)
        self.feed(148, seconds=.15)
        self.assertEqual(self.a.phase, "top")
        self.ramp(148, 90, seconds=1.5)
        self.feed(90)
        self.assertEqual(len(self.a.reps), 1)

    def test_brief_top_at_camera_frame_rate_is_detected(self):
        self.feed(90, seconds=.8)
        self.ramp(90, 140, seconds=1.5)
        for _ in range(2):
            self.t += 1/15
            self.a.update([person(148)], self.t)
        self.assertEqual(self.a.phase, "top")
        self.ramp(148, 90, seconds=1.5)
        self.feed(90)
        self.assertEqual(len(self.a.reps), 1)

    def test_one_frame_top_spike_is_not_a_rep(self):
        self.feed(90, seconds=.8)
        self.ramp(90, 140)
        self.feed(175, seconds=.05)
        self.ramp(140, 90)
        self.feed(90)
        self.assertEqual(len(self.a.reps), 0)

    def test_degenerate_and_nonfinite_points_rejected(self):
        p = person(); p["keypoints"][7] = list(p["keypoints"][5])
        self.assertEqual(self.a.update([p], self.t)["signal"], "invalid_pose")
        p = person(); p["keypoints"][7][0] = float("nan")
        self.assertEqual(self.a.update([p], self.t+.05)["signal"], "low_confidence")

    def test_reset_clears_counts_and_pauses(self):
        self.cycle(); self.a.reset()
        self.assertEqual(self.a.snapshot()["count"], 0)
        self.assertFalse(self.a.active)

    def test_initially_paused(self):
        self.a.set_active(False)
        self.cycle()
        self.assertEqual(len(self.a.reps), 0)


if __name__ == "__main__":
    unittest.main()
