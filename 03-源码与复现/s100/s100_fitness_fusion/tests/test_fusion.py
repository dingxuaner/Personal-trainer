import copy
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fusion_analysis import FusionCoach, recognize, select_highest
from test_source_s100_squat_coach import person as squat_person
from test_source_s100_shoulder_coach import person as shoulder_person


def squat_pose(degrees=175, lean=10):
    original=squat_person(degrees,lean=lean)
    pts=[[float(p[0]),float(p[1]),.95] for p in original['xy']]
    for s,e,w,h in ((5,7,9,11),(6,8,10,12)):
        pts[w]=[pts[h][0]-60,pts[h][1]-20,.95]
        pts[e]=[(pts[s][0]+pts[w][0])/2,(pts[s][1]+pts[w][1])/2,.95]
    visible=[pts[i] for i in (5,6,7,8,9,10,11,12,13,14,15,16)]
    box=[min(p[0] for p in visible)-30,min(p[1] for p in visible)-50,
         max(p[0] for p in visible)+30,max(p[1] for p in visible)+20]
    return {'score':.95,'bbox':box,'keypoints':pts}


def push_pose(degrees=175,hip_offset=0):
    pts=[[250.,250.,.95] for _ in range(17)]
    for s,e,w,h,k,a,offset in ((5,7,9,11,13,15,0),(6,8,10,12,14,16,5)):
        shoulder=(250.+offset,350.)
        elbow=(300.+offset,430.)
        phi=math.atan2(shoulder[1]-elbow[1],shoulder[0]-elbow[0])+math.radians(degrees)
        wrist=(elbow[0]+100*math.cos(phi),elbow[1]+100*math.sin(phi))
        for i,p in [(s,shoulder),(e,elbow),(w,wrist),(h,(550.+offset,350.+hip_offset)),
                    (k,(730.+offset,350.)),(a,(900.+offset,350.))]:
            pts[i]=[p[0],p[1],.95]
    return {'score':.95,'bbox':[200.,280.,950.,550.],'keypoints':pts}


def shoulder_pose(degrees=90):
    return shoulder_person(degrees)


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())
        self.coach=FusionCoach(self.config)
        self.now=0

    def feed(self,p,seconds=.5,extra=None):
        for _ in range(round(seconds/.05)):
            self.now+=.05
            people=([p] if p is not None else [])+(extra or [])
            self.winner,self.result=self.coach.update(people,1280,720,self.now)
        return self.result

    def ramp(self,f,start,end,seconds=1.5):
        steps=round(seconds/.05)
        for i in range(1,steps+1):
            self.feed(f(start+(end-start)*i/steps),.05)

    def squat_cycle(self,depth=85,lean=10):
        f=lambda a:squat_pose(a,lean)
        self.feed(f(175),1.2)
        self.ramp(f,175,depth)
        self.feed(f(depth),.5)
        self.ramp(f,depth,175)
        return self.feed(f(175),.7)

    def push_cycle(self,depth=85,offset=0):
        f=lambda a:push_pose(a,offset)
        self.feed(f(175),1)
        self.ramp(f,175,depth,1)
        self.feed(f(depth),.4)
        self.ramp(f,depth,175,1)
        return self.feed(f(175),.7)

    def shoulder_cycle(self):
        self.feed(shoulder_pose(90),1.2)
        self.ramp(shoulder_pose,90,175,2.4)
        self.feed(shoulder_pose(175),.5)
        self.ramp(shoulder_pose,175,90,2.4)
        return self.feed(shoulder_pose(90),.7)

    def test_posture_routes(self):
        for expected,p in [('squat',squat_pose()),('squat',squat_pose(85)),
                           ('pushup',push_pose()),('pushup',push_pose(85)),
                           ('shoulder_press',shoulder_pose()),('shoulder_press',shoulder_pose(175))]:
            self.assertEqual(recognize(p,1280,720,self.config)[0],expected)

    def test_three_actions_switch_and_keep_separate_counts(self):
        self.squat_cycle()
        self.push_cycle()
        result=self.shoulder_cycle()
        self.assertEqual({k:v['total'] for k,v in result['counts'].items()},
                         {'squat':1,'pushup':1,'shoulder_press':1})
        self.assertEqual([r['exercise'] for r in result['history']],['squat','pushup','shoulder_press'])
        self.assertTrue(all(r['reasons'] for r in result['history']))

    def test_shallow_squat_records_reason(self):
        r=self.squat_cycle(depth=125)
        self.assertEqual(r['counts']['squat']['adjust'],1)
        self.assertIn('下蹲幅度',r['history'][-1]['reasons'][0])

    def test_pushup_sag_is_recorded(self):
        r=self.push_cycle(offset=65)
        self.assertEqual(r['counts']['pushup']['adjust'],1)
        self.assertTrue(any('塌腰' in x for x in r['history'][-1]['reasons']))

    def test_score_winner_is_per_frame_and_not_sticky(self):
        low=squat_pose();low['score']=.7
        high=shoulder_pose();high['score']=.99
        self.assertIs(select_highest([low,high],.6),high)
        self.assertIs(select_highest([high,low],.6),high)
        high['score']=.65
        self.assertIs(select_highest([high,low],.6),low)

    def test_winner_bad_keypoints_does_not_fall_back(self):
        low=squat_pose();low['score']=.8
        high=shoulder_pose();high['score']=.99
        for point in high['keypoints']:point[2]=.1
        r=self.feed(high,.8,[low])
        self.assertIs(self.winner,high)
        self.assertEqual(r['exercise'],'unknown')
        self.assertFalse(any(v['total'] for v in r['counts'].values()))

    def test_person_change_cancels_unfinished_motion(self):
        self.feed(squat_pose(),1)
        self.ramp(squat_pose,175,85)
        self.feed(squat_pose(85),.5)
        replacement=squat_pose();replacement['score']=.99
        for p in replacement['keypoints']:p[0]+=450
        replacement['bbox']=[x+450 if i%2==0 else x for i,x in enumerate(replacement['bbox'])]
        self.feed(replacement,1)
        self.assertEqual(self.result['counts']['squat']['total'],0)
        self.assertGreater(self.result['target_changes'],0)

    def test_pose_loss_no_phantom_rep(self):
        self.feed(squat_pose(),1)
        self.ramp(squat_pose,175,85)
        self.feed(squat_pose(85),.4)
        self.feed(None,1)
        self.feed(squat_pose(),1)
        self.assertEqual(self.result['counts']['squat']['total'],0)

    def test_idle_and_unknown_do_not_count(self):
        self.feed(squat_pose(),3)
        self.feed(push_pose(),3)
        self.feed(shoulder_pose(175),3)
        low=squat_pose();low['score']=.3
        self.feed(low,1)
        self.assertIsNone(self.winner)
        self.assertTrue(all(x['total']==0 for x in self.result['counts'].values()))

    def test_reset_clears_all_three_counters(self):
        self.squat_cycle()
        self.coach.reset()
        self.feed(squat_pose(),1)
        self.assertTrue(all(x['total']==0 for x in self.result['counts'].values()))
        self.assertEqual(self.result['history'],[])

    def test_relaxed_press_counts_without_full_extension(self):
        self.feed(shoulder_pose(90),.8)
        self.ramp(shoulder_pose,90,140,1.1)
        self.feed(shoulder_pose(140),.25)
        self.ramp(shoulder_pose,140,90,1.1)
        result=self.feed(shoulder_pose(90),.4)
        self.assertEqual(result['counts']['shoulder_press']['total'],1)
        self.assertEqual(result['counts']['shoulder_press']['passed'],1)

    def test_relaxed_press_accepts_lower_preparation_elbows(self):
        pose=shoulder_pose(90)
        # Elbows 100 px below shoulders (torso length 260 px), while preserving
        # a real 90-degree bend instead of translating a fixed wrist shape.
        pose['keypoints'][7]=[350.,400.,1.]
        pose['keypoints'][9]=[250.,310.,1.]
        pose['keypoints'][8]=[730.,400.,1.]
        pose['keypoints'][10]=[830.,310.,1.]
        self.assertEqual(recognize(pose,1280,720,self.config)[0],'shoulder_press')
        result=self.feed(pose,1)
        self.assertEqual(result['exercise'],'shoulder_press')
        self.assertEqual(self.coach.shoulder.phase,'bottom')

    def test_relaxed_press_still_rejects_curls_and_small_partial_motion(self):
        curl=shoulder_person(90,curl=True)
        self.assertNotEqual(recognize(curl,1280,720,self.config)[0],'shoulder_press')
        self.feed(shoulder_pose(90),.8)
        self.ramp(shoulder_pose,90,128,1)
        self.ramp(shoulder_pose,128,90,1)
        result=self.feed(shoulder_pose(90),.4)
        self.assertEqual(result['counts']['shoulder_press']['total'],0)

    def test_halfbody_press_does_not_require_visible_hips(self):
        def half(a):
            p=shoulder_pose(a)
            for i in (11,12,13,14,15,16):p['keypoints'][i]=[500.,710.,.1]
            return p
        self.assertEqual(recognize(half(175),1280,720,self.config)[0],'shoulder_press')
        self.feed(half(90),1)
        self.ramp(half,90,160,1.5)
        self.feed(half(160),.3)
        self.ramp(half,160,90,1.5)
        r=self.feed(half(90),.5)
        self.assertEqual(r['counts']['shoulder_press']['total'],1)
        self.assertIsNone(r['metrics']['trunk_lean_deg'])

    def test_offscreen_hips_with_high_scores_use_upper_body_mode(self):
        p=shoulder_pose(160)
        p['keypoints'][11]=[440.,800.,.9]
        p['keypoints'][12]=[640.,800.,.9]
        self.assertEqual(recognize(p,1280,720,self.config)[0],'shoulder_press')

    def test_unrecognized_frame_never_displays_previous_squat(self):
        self.feed(squat_pose(),1)
        p=shoulder_pose(90)
        for i in range(5,17):p['keypoints'][i][2]=.1
        self.feed(p,.05)
        self.assertEqual(self.result['exercise'],'unknown')

    def test_horizontal_pose_with_invalid_support_is_not_squat(self):
        p=push_pose()
        for i in (7,8,9,10):p['keypoints'][i][2]=.1
        self.assertEqual(recognize(p,1280,720,self.config)[0],'unknown')

    def test_squat_hands_at_chest_not_classified_as_press(self):
        p=shoulder_pose(20)
        self.assertNotEqual(recognize(p,1280,720,self.config)[0],'shoulder_press')


if __name__=='__main__':unittest.main()
