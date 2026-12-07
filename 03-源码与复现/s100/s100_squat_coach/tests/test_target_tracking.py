import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from target_tracking import TargetSelector
from squat_analysis import SquatAnalyzer
from test_squat_analysis import person


def detection(x=0, score=.85, angle=175):
    p = person(angle)
    p['score'] = score
    p['xy'] = [(a+x,b) for a,b in p['xy']]
    points = [p['xy'][i] for i in (5,6,11,12,13,14,15,16)]
    p['box'] = (min(a for a,b in points)-40, min(b for a,b in points)-50,
                max(a for a,b in points)+40, max(b for a,b in points)+20)
    return p


class TestTargetTracking(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())
        self.selector = TargetSelector(self.config)
        self.now = 0

    def frame(self, people, frames=1):
        for _ in range(frames):
            self.now += .1
            self.target,self.status = self.selector.update(people,(1280,720),self.now)
        return self.target

    def lock(self, p=None):
        p = p or detection()
        self.frame([p],frames=8)
        self.assertIsNotNone(self.target)

    def test_threshold_noise_and_transient_detection(self):
        self.frame([detection(score=.64)],frames=20)
        self.assertIsNone(self.target)
        self.assertEqual(self.status['accepted_detections'],0)
        self.frame([detection(score=.95)],frames=2)
        self.assertIsNone(self.target)
        self.frame([],frames=1)
        self.assertIsNone(self.target)
        self.assertFalse(self.status['target_locked'])

    def test_select_highest_confidence_stable_candidate(self):
        a,b = detection(score=.8),detection(x=350,score=.95)
        self.frame([a,b],frames=8)
        self.assertIsNotNone(self.target)
        self.assertEqual(self.target['score'],.95)
        self.assertEqual(self.status['ignored_detections'],1)

    def test_higher_confidence_passerby_does_not_replace_target(self):
        self.lock()
        original=detection(x=8,score=.7)
        passerby=detection(x=350,score=.99)
        self.frame([passerby,original],frames=8)
        self.assertEqual(self.target['score'],.7)
        self.assertEqual(self.status['target_state'],'locked')

    def test_short_occlusion_then_return(self):
        self.lock()
        self.frame([detection(x=350,score=.99)],frames=3)
        self.assertIsNone(self.target)
        self.assertTrue(self.status['target_locked'])
        self.frame([detection(x=10),detection(x=350,score=.99)])
        self.assertIsNotNone(self.target)
        self.assertEqual(self.target['score'],.85)

    def test_low_confidence_existing_target_is_skipped(self):
        self.lock()
        self.frame([detection(score=.5),detection(x=350,score=.99)],frames=3)
        self.assertIsNone(self.target)
        self.assertEqual(self.status['ignored_detections'],2)

    def test_long_absence_needs_explicit_reselection(self):
        self.lock()
        self.frame([],frames=12)
        self.frame([detection(x=350,score=.99)],frames=20)
        self.assertIsNone(self.target)
        self.assertEqual(self.status['target_state'],'lost')
        self.selector.reset()
        self.frame([detection(x=350,score=.99)],frames=8)
        self.assertIsNotNone(self.target)

    def test_overlapping_candidates_pause_instead_of_switching(self):
        self.lock()
        self.frame([detection(x=5),detection(x=-5,score=.99)])
        self.assertIsNone(self.target)
        self.assertEqual(self.status['target_state'],'ambiguous')

    def test_invalid_box_or_nan_never_becomes_target(self):
        bad = detection(score=.99)
        bad['box'] = (0,0,0,0)
        other = detection(score=.99)
        other['xy'][5] = (float('nan'),200)
        self.frame([bad,other],frames=20)
        self.assertEqual(self.status['accepted_detections'],0)

    def test_full_squat_with_bystanders(self):
        analyzer = SquatAnalyzer(self.config)
        def hold(angle,frames):
            for _ in range(frames):
                self.frame([detection(angle=angle),detection(x=350,score=.75),detection(x=-300,score=.5)])
                analyzer.update([self.target] if self.target else [],(1280,720),self.now)
        hold(175,18)
        for angle in [160,145,130,115,90]:hold(angle,3)
        hold(90,8)
        for angle in [115,130,145,160,175]:hold(angle,3)
        hold(175,12)
        self.assertEqual(analyzer.total,1)
        self.assertEqual(analyzer.passed,1)
        analyzer.reset_tracking()
        self.assertEqual(analyzer.total,1)
        self.assertFalse(analyzer.armed)


if __name__ == '__main__':
    unittest.main()
