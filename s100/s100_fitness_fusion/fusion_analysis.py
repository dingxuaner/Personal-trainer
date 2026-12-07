"""Automatic rule-based exercise routing with per-frame highest-score selection.

One RGB pose is analyzed at a time. An uncertain frame or a subject change cannot
finish a repetition. This is posture-based recognition of three supported
exercises, not an unrestricted trained action-recognition network.
"""
import math

import numpy as np

from engines.squat_analysis import SquatAnalyzer
from engines.pushup_analysis import PushupAnalyzer, Rules, measure
from engines.shoulder_analysis import ShoulderAnalyzer, Settings, angle, box_iou, valid_box, observe_press

LABELS = {'squat': '深蹲', 'pushup': '俯卧撑', 'shoulder_press': '推肩', 'unknown': '等待识别'}
SIGNALS = {'low_confidence': '手臂关键点置信度不足，请调整站位', 'face_camera': '推肩请正对摄像头',
           'invalid_pose': '关键点不完整，请调整距离', 'press_position': '请让双手和肘部保持推肩姿态',
           'no_person': '等待清晰的人体骨架'}


def select_highest(people, threshold):
    """Never substitute a lower-ranked pose when the winning pose is occluded."""
    candidates = [p for p in people if isinstance(p.get('score'), (int, float))
                  and math.isfinite(p['score']) and 0 < p['score'] <= 1]
    winner = max(candidates, key=lambda p: p['score'], default=None)
    return winner if winner is not None and winner['score'] >= threshold else None


def usable(person):
    if person is None or not valid_box(person.get('bbox')):
        return False
    pts = person.get('keypoints')
    if not isinstance(pts, (list, tuple)) or len(pts) != 17:
        return False
    return all(len(p) == 3 and all(math.isfinite(float(v)) for v in p)
               and 0 <= p[2] <= 1 for p in pts)


def legacy_person(person):
    points = np.asarray(person['keypoints'], dtype=float)
    return {'score': person['score'], 'box': person['bbox'],
            'xy': points[:, :2], 'confidence': points[:, 2]}


def geometry(person, width, height, confidence):
    pts = person['keypoints']
    def visible(indices):
        return all(pts[i][2] >= confidence and 4 <= pts[i][0] < width-4
                   and 4 <= pts[i][1] < height-4 for i in indices)
    sides = []
    for indices in ((5, 11, 13, 15), (6, 12, 14, 16)):
        if visible(indices):
            sh, hip, knee, ankle = [pts[i] for i in indices]
            if min(math.dist(a[:2], b[:2]) for a,b in ((sh,hip),(hip,knee),(knee,ankle))) > 12:
                sides.append((min(pts[i][2] for i in indices), indices))
    side = max(sides, default=(0, None))[1]
    return pts, visible, side


def recognize(person, width, height, config):
    """Return a supported posture family and observable evidence, or unknown."""
    confidence = config['selection']['keypoint_confidence']
    rules = config['recognition']
    pts, visible, side = geometry(person, width, height, confidence)
    # Identify the exercise family before judging form. A sagging hip must not
    # make a push-up disappear or get relabelled as a squat.
    horizontal = False
    for sh_i, e_i, w_i, hip_i, knee_i, ankle_i in ((5,7,9,11,13,15),(6,8,10,12,14,16)):
        if not visible((sh_i,hip_i,ankle_i)):
            continue
        sh, hip, ankle = pts[sh_i],pts[hip_i],pts[ankle_i]
        dx,dy = ankle[0]-sh[0],ankle[1]-sh[1]
        length=math.hypot(dx,dy)
        torso_angle=math.degrees(math.atan2(abs(hip[1]-sh[1]),abs(hip[0]-sh[0])))
        body_angle=math.degrees(math.atan2(abs(dy),abs(dx)))
        along=((hip[0]-sh[0])*dx+(hip[1]-sh[1])*dy)/max(1,length**2)
        if visible((hip_i,knee_i,ankle_i)):
            try:
                if angle(pts[hip_i],pts[knee_i],pts[ankle_i])<135:
                    continue
            except ValueError:
                continue
        if length>max(45,.08*width) and body_angle<=rules['horizontal_body_max_angle'] and torso_angle<=60 and .12<along<.85:
            horizontal=True
            if visible((e_i,w_i)) and pts[w_i][1]>=sh[1]-.08*length:
                return 'pushup', '肩到脚踝接近水平且双臂支撑，符合俯卧撑姿态'
    observation,press_signal=observe_press(person,Settings(**config['shoulder_press']),(width,height))
    press_bend = (observation is not None and min(observation['raw']) >=
                  max(35,config['shoulder_press']['bottom_min_deg']-10))
    if observation and observation['press_position'] and press_bend and not horizontal:
        if observation['lean'] is None or observation['lean']<rules['standing_torso_max_angle']:
            return 'shoulder_press', ('双肩、双肘和双腕符合推肩姿态；髋部不可见，暂不评价躯干倾斜'
                                      if not observation['hips_visible'] else '双臂位于肩部附近或头顶，符合推肩姿态')
    if horizontal:
        return 'unknown','身体接近水平，请露出支撑侧的肩、肘、腕和脚踝以识别俯卧撑'
    if side is not None:
        sh,hip,knee,ankle = [pts[i] for i in side]
        torso = math.dist(sh[:2], hip[:2])
        upright = sh[1] < hip[1] < ankle[1] and knee[1] < ankle[1]
        lean = math.degrees(math.atan2(abs(sh[0]-hip[0]), max(1.,hip[1]-sh[1])))
        # Positive evidence of a side view is needed; hidden far shoulder alone
        # does not prove that a frontal person is suitable for squat analysis.
        side_view = visible((5,6)) and math.dist(pts[5][:2],pts[6][:2])/torso <= rules['side_width_ratio']
        arms_up = sum(visible((s,w)) and pts[w][1] < pts[s][1]-.25*torso for s,w in ((5,9),(6,10)))
        body_from_vertical=math.degrees(math.atan2(abs(ankle[0]-sh[0]),max(1.,ankle[1]-sh[1])))
        if upright and body_from_vertical < 90-rules['horizontal_body_max_angle'] and lean <= rules['standing_torso_max_angle'] and side_view and arms_up < 2:
            return 'squat', '侧面站立或下蹲姿态，使用髋、膝、踝角度判断动作'
    if observation and not observation['press_position']:
        return 'unknown','若做推肩，请将手腕抬到肩部附近并抬起双肘；当前未达到推肩准备位置'
    if press_signal=='low_confidence':
        return 'unknown','推肩需让双肩、双肘、双腕清晰入镜；深蹲和俯卧撑需全身侧拍'
    return 'unknown', '当前姿态不明确；深蹲/俯卧撑请侧拍，推肩请正拍'


class FusionCoach:
    def __init__(self, config):
        self.config = config
        s = config['selection']
        if not 0 < s['person_confidence'] <= 1 or not 0 < s['keypoint_confidence'] <= 1:
            raise ValueError('Confidence thresholds must be in (0, 1]')
        if config['recognition']['confirm_seconds'] <= 0 or s['missing_reset_seconds'] <= 0:
            raise ValueError('Confirmation and loss times must be positive')
        self.reset()

    def reset(self):
        self.squat = SquatAnalyzer(self.config['squat'])
        self.pushup = PushupAnalyzer(Rules(**self.config['pushup']))
        self.shoulder = ShoulderAnalyzer(Settings(**self.config['shoulder_press']))
        self.shoulder.set_active(True)
        self.active = None
        self.pending = self.pending_since = None
        self.previous_person = None
        self.last_seen = None
        self.last_time = None
        self.last_recognized = None
        self.records = []
        self.target_changes = 0

    def clear_cycles(self):
        self.squat.reset_tracking()
        self.pushup.clear_tracking()
        self.shoulder.set_active(True)
        self.shoulder.last_valid = self.shoulder.last_center = None
        self.shoulder.last_scale = self.shoulder.last_target_box = None
        self.active = None
        self.pending = self.pending_since = None
        self.last_recognized = None

    def _switched(self, person):
        old = self.previous_person
        if old is None:
            return False
        if box_iou(old['bbox'], person['bbox']) < self.config['selection']['switch_iou']:
            return True
        common = [i for i in (5,6,11,12) if min(old['keypoints'][i][2], person['keypoints'][i][2]) >= self.config['selection']['keypoint_confidence']]
        if not common:
            return True
        scale = max(80.,math.hypot(old['bbox'][2]-old['bbox'][0],old['bbox'][3]-old['bbox'][1]))
        shift = sum(math.dist(old['keypoints'][i][:2],person['keypoints'][i][:2]) for i in common)/len(common)/scale
        return shift > self.config['selection']['switch_pose_distance']

    def _empty(self, now, width, height):
        self.squat.update([], (width,height), now)
        self.pushup.update([], width,height,now)
        self.shoulder.update([],now)

    def _counts(self):
        shoulder_passed = sum(p['within_demo_rules'] for p in self.shoulder.reps)
        return {'squat': {'total': self.squat.total, 'passed': self.squat.passed, 'adjust': self.squat.adjust},
                'pushup': {'total': self.pushup.total, 'passed': self.pushup.passed,
                           'adjust': self.pushup.total-self.pushup.passed-self.pushup.uncertain,
                           'uncertain':self.pushup.uncertain},
                'shoulder_press': {'total': len(self.shoulder.reps), 'passed': shoulder_passed,
                                   'adjust': len(self.shoulder.reps)-shoulder_passed}}

    def _snapshot(self, message, evidence, person, people, phase='waiting', metrics=None, selected_valid=False, display_exercise=None):
        display = display_exercise if display_exercise is not None else self.active or 'unknown'
        name=LABELS[display]
        if display=='squat' and phase in ('standing','waiting'):
            name='站立 / 深蹲准备'
        elif display=='shoulder_press' and phase=='准备':
            name='推肩准备'
        elif display=='pushup' and phase in ('setup','top'):
            name='俯卧撑准备'
        return {'exercise': display, 'exercise_name': name,
                'phase': phase, 'feedback': message, 'recognition_reason': evidence,
                'counts': self._counts(), 'history': self.records[-10:],
                'target_confidence': None if person is None else round(person['score'],3),
                'detections': len(people), 'ignored_detections': len(people)-(1 if person is not None else 0),
                'target_changes': self.target_changes, 'tracking': selected_valid, 'metrics': metrics or {}}

    def update(self, people, width, height, now):
        if not math.isfinite(now) or self.last_time is not None and now <= self.last_time:
            raise ValueError('Timestamp must be finite and strictly increasing')
        gap = self.last_time is not None and now-self.last_time > self.config['selection']['missing_reset_seconds']
        self.last_time = now
        winner = select_highest(people, self.config['selection']['person_confidence'])
        if gap:
            self.clear_cycles()
            self.previous_person = None
        if not usable(winner):
            self._empty(now,width,height)
            if self.last_seen is None or now-self.last_seen > self.config['selection']['missing_reset_seconds']:
                self.clear_cycles()
                self.previous_person = None
            return None, self._snapshot('最高置信度人物关键点不可用或人物置信度不足，暂停分析', '', winner, people,display_exercise='unknown')
        changed = self._switched(winner)
        if changed:
            self.target_changes += 1
            self.clear_cycles()
        # Immutable copy because source detectors can reuse mutable containers.
        self.previous_person = {'bbox': list(winner['bbox']), 'keypoints': [list(p) for p in winner['keypoints']]}
        self.last_seen = now
        candidate,evidence = recognize(winner,width,height,self.config)
        warmed_state = None
        if candidate != self.active:
            if candidate != self.pending:
                self.pending, self.pending_since = candidate, now
            # Do not feed the wrong exercise while another pose is being confirmed.
            if candidate == 'shoulder_press' and self.active is None:
                # Confirming the exercise must not discard a valid starting
                # bottom pose from the first 250ms of a short video/camera cycle.
                self.squat.update([], (width,height), now)
                self.pushup.update([], width,height,now)
                warmed_state = self.shoulder.update([winner],now,(width,height))
            else:
                self._empty(now,width,height)
            if candidate == 'unknown':
                if self.last_recognized is not None and now-self.last_recognized > self.config['recognition']['lost_seconds']:
                    self.clear_cycles()
                return winner,self._snapshot(evidence, evidence,winner,people,selected_valid=True,display_exercise='unknown')
            if now-self.pending_since < self.config['recognition']['confirm_seconds']:
                return winner,self._snapshot(('最高置信度人物已切换，' if changed else '')+'正在确认'+LABELS[candidate]+'姿态',evidence,winner,people,selected_valid=True,display_exercise='unknown')
            if warmed_state is None:
                self.clear_cycles()
            self.active = candidate
        self.pending = self.pending_since = None
        self.last_recognized = now
        before = self._counts()[self.active]['total']
        record = None
        if self.active == 'squat':
            state = self.squat.update([legacy_person(winner)],(width,height),now)
            message,phase = state['feedback'], state['phase']
            metrics = {k:state[k] for k in ('knee_angle','torso_lean','side')}
            if phase in ('standing','waiting'):
                evidence = '站立／深蹲准备姿态，尚不代表已完成深蹲；需要可见的髋部下移和屈膝过程'
            if self.squat.total > before:
                r = self.squat.last_result
                record = {'passed':r['passed'],'reasons':r['reasons'],'details':r}
        elif self.active == 'pushup':
            state = self.pushup.update([legacy_person(winner)],width,height,now)
            message,phase = state['feedback'],state['phase']
            metrics = {k:state[k] for k in ('elbow','hip_percent','side')}
            if self.pushup.total > before:
                r = self.pushup.last_rep
                record = {'passed':r['passed'],'assessment':r['assessment'],'reasons':r['issues'],'details':r}
        else:
            state = warmed_state or self.shoulder.update([winner],now,(width,height))
            message = SIGNALS.get(state['signal'],state['message'])
            if state['warnings']:
                message = '；'.join(state['warnings'])
            phase,metrics = state['phase_text'],state['metrics']
            if len(self.shoulder.reps) > before:
                r = self.shoulder.last_rep
                record = {'passed':r['within_demo_rules'],'reasons':r['feedback'],'details':r}
        if record:
            record.update(exercise=self.active,exercise_name=LABELS[self.active],number=before+1)
            if not record['reasons']:
                record['reasons'] = (['双臂达到当前幅度和节奏条件；髋部不可见，未评价躯干倾斜']
                                     if record['details'].get('unassessed_checks') else
                                     ['动作完成，达到当前设定的幅度、姿态和节奏条件'])
            self.records.append(record)
            self.records = self.records[-100:]
            message = LABELS[self.active]+'第 '+str(before+1)+' 次：'+'；'.join(record['reasons'])
        return winner,self._snapshot(message,evidence,winner,people,phase,metrics,True)
