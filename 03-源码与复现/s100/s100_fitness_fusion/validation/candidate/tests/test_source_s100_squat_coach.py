import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engines.squat_analysis import SquatAnalyzer, joint_angle


def person(angle=175., lean=10., front=False, confidence=0.95):
    theta, phi = math.radians(angle), math.radians(lean)
    knee, ankle = (500.,470.), (500.,650.)
    hip = (500.-180*math.sin(theta), 470.+180*math.cos(theta))
    shoulder = (hip[0]-180*math.sin(phi), hip[1]-180*math.cos(phi))
    xy = [(500.,200.) for _ in range(17)]
    for ids in [(5,11,13,15),(6,12,14,16)]:
        for i,p in zip(ids,[shoulder,hip,knee,ankle]):
            xy[i] = p
    if front:
        xy[6] = (xy[6][0]+150, xy[6][1])
    return {'score': .95, 'xy': xy, 'confidence': [confidence]*17}


class TestSquatAnalyzer(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())['squat']
        self.analyzer = SquatAnalyzer(self.config)
        self.now = 0.

    def hold(self, angle, frames=12, lean=10., people=None):
        for _ in range(frames):
            self.now += .1
            p = [person(angle,lean)] if people is None else people
            self.result = self.analyzer.update(p,(1280,720),self.now)
        return self.result

    def ramp(self, angles, lean=10.):
        for a in angles:
            self.hold(a,frames=2,lean=lean)

    def rep(self, depth=85., lean=10.):
        self.hold(175)
        self.ramp([160,145,130,115,depth],lean)
        self.hold(depth,frames=8,lean=lean)
        self.ramp([115,130,145,160,175],lean)
        return self.hold(175)

    def test_geometry(self):
        self.assertAlmostEqual(joint_angle((0,0),(0,1),(1,1)),90)
        self.assertAlmostEqual(joint_angle((0,0),(0,1),(0,2)),180)

    def test_complete_rep_and_no_idle_double_count(self):
        result = self.rep()
        self.assertEqual((result['total'],result['passed'],result['adjust']),(1,1,0))
        self.hold(175,frames=40)
        self.assertEqual(self.result['total'],1)
        self.rep()
        self.assertEqual(self.result['passed'],2)

    def test_shallow_rep_needs_adjustment(self):
        result = self.rep(depth=125)
        self.assertEqual((result['total'],result['passed'],result['adjust']),(1,0,1))
        self.assertIn('下蹲幅度未达到设定条件',result['last_result']['reasons'])

    def test_sustained_lean_is_recorded(self):
        result = self.rep(lean=60)
        self.assertEqual(result['adjust'],1)
        self.assertIn('躯干倾斜超过设定范围',result['last_result']['reasons'])

    def test_no_start_in_bottom_pose(self):
        self.hold(85)
        self.ramp([115,145,175])
        result=self.hold(175)
        self.assertEqual(result['total'],0)
        self.assertTrue(self.analyzer.armed)

    def test_pose_loss_drops_incomplete_rep(self):
        self.hold(175)
        self.ramp([145,120,85])
        self.hold(85)
        self.hold(85,people=[],frames=10)
        result=self.hold(175)
        self.assertEqual(result['total'],0)

    def test_time_gap_without_missing_frames_drops_rep(self):
        self.hold(175)
        self.hold(85)
        self.now += 2
        result=self.hold(175)
        self.assertEqual(result['total'],0)

    def test_multiple_people_and_low_confidence(self):
        result=self.hold(175,people=[person(),person()])
        self.assertFalse(result['tracking'])
        self.assertFalse(self.analyzer.armed)
        result=self.hold(175,people=[person(confidence=.2)])
        self.assertFalse(result['tracking'])

    def test_front_view_does_not_count(self):
        result=self.hold(175,people=[person(front=True)])
        self.assertFalse(result['tracking'])
        self.assertEqual(result['total'],0)

    def test_timeout_and_reset(self):
        self.hold(175)
        self.hold(85,frames=280)
        self.hold(175)
        self.assertEqual(self.result['total'],0)
        self.rep()
        self.analyzer.reset()
        result=self.hold(175)
        self.assertEqual(result['total'],0)
        self.assertEqual(result['history'],[])


if __name__ == '__main__':
    unittest.main()
