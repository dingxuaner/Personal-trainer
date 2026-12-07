"""Configurable, time-based side-view squat analysis for COCO-17 poses.

This is an independent YOLO-17 adaptation of the angle/state-machine approach
demonstrated by LearnOpenCV, not its MediaPipe classifier or thresholds.
"""
import math

SIDE = {'left': (5, 11, 13, 15), 'right': (6, 12, 14, 16)}


def joint_angle(a, b, c):
    u = (a[0]-b[0], a[1]-b[1])
    v = (c[0]-b[0], c[1]-b[1])
    length = math.hypot(*u) * math.hypot(*v)
    if length < 1e-6:
        raise ValueError('Degenerate joint geometry')
    return math.degrees(math.acos(max(-1., min(1., (u[0]*v[0]+u[1]*v[1])/length))))


class SquatAnalyzer:
    def __init__(self, config):
        self.c = config
        if not 0 < config['target_knee_angle'] < config['start_knee_angle'] < config['stand_knee_angle'] <= 180:
            raise ValueError('Require target < start < stand <= 180 degrees')
        for key in ('stand_hold_seconds', 'depth_hold_seconds', 'lean_hold_seconds',
                    'min_rep_seconds', 'max_rep_seconds', 'lost_pose_seconds', 'smoothing_time_seconds'):
            if config[key] <= 0:
                raise ValueError(key + ' must be positive')
        if config['max_rep_seconds'] <= config['min_rep_seconds']:
            raise ValueError('max_rep_seconds must exceed min_rep_seconds')
        for key in ('person_confidence', 'keypoint_confidence'):
            if not 0 < config[key] < 1:
                raise ValueError(key + ' must be between zero and one')
        self.reset()

    def reset(self):
        self.total = self.passed = self.adjust = 0
        self.history = []
        self.last_result = None
        self.last_valid = None
        self.last_clock = None
        self.center = None
        self._clear_attempt()

    def _clear_attempt(self):
        self.phase = 'waiting'
        self.armed = False
        self.side = None
        self.stand_since = self.started = self.depth_since = self.lean_since = None
        self.depth_reached = self.lean_flag = False
        self.min_knee = 180.
        self.max_lean = 0.
        self.filtered = None
        self.filter_time = None
        self.neutral_hip_y = self.neutral_leg_length = self.neutral_knee = None
        self.max_hip_drop = 0.

    def reset_tracking(self):
        """Discard incomplete motion when explicitly selecting another trainer."""
        self._clear_attempt()
        self.last_valid = None
        self.center = None

    def _missing(self, message, now):
        # A missing frame breaks continuous holds; never count unseen motion.
        self.stand_since = self.depth_since = self.lean_since = None
        if self.last_valid is None or now-self.last_valid > self.c['lost_pose_seconds']:
            self._clear_attempt()
            self.center = None
        return self._status(message, None, None, False)

    def _status(self, message, knee, lean, valid):
        return {'phase': self.phase, 'tracking': valid, 'feedback': message,
                'knee_angle': None if knee is None else round(knee, 1),
                'torso_lean': None if lean is None else round(lean, 1),
                'side': self.side, 'depth_reached': self.depth_reached,
                'total': self.total, 'passed': self.passed, 'adjust': self.adjust,
                'last_result': self.last_result, 'history': self.history[-5:]}

    def update(self, people, image_size, now):
        if self.last_clock is not None and now < self.last_clock:
            raise ValueError('Time must be monotonic')
        self.last_clock = now
        if self.last_valid is not None and now-self.last_valid > self.c['lost_pose_seconds']:
            self._clear_attempt()
            self.center = None
        width, height = image_size
        candidates = [p for p in people if p['score'] >= self.c['person_confidence']]
        if not candidates:
            return self._missing('请侧身站在镜头前，让肩、髋、膝、踝完整入镜', now)
        if len(candidates) != 1:
            return self._missing('检测到多人，请让画面中仅有一位训练者', now)
        person = candidates[0]
        xy, conf = person['xy'], person['confidence']
        available = {}
        for side, indices in SIDE.items():
            points = [xy[i] for i in indices]
            if any(conf[i] < self.c['keypoint_confidence'] for i in indices):
                continue
            if any(not (8 <= p[0] < width-8 and 8 <= p[1] < height-8) for p in points):
                continue
            if any(math.dist(points[i], points[i+1]) < 20 for i in range(3)):
                continue
            available[side] = (min(float(conf[i]) for i in indices), points)
        if not available:
            return self._missing('关键点不完整或靠近画面边缘，请退后并保持全身可见', now)
        side = self.side if self.side in available else max(available, key=lambda k: available[k][0])
        if self.started is not None and self.side not in available:
            return self._missing('训练侧关键点被遮挡，请保持侧身和全身可见', now)
        sh, hip, knee, ankle = available[side][1]
        torso = math.dist(sh, hip)
        if not sh[1] < hip[1] < ankle[1] or not knee[1] < ankle[1]:
            return self._missing('请站立侧拍，本程序用于侧面深蹲', now)
        if min(float(conf[5]), float(conf[6])) >= self.c['keypoint_confidence']:
            if math.dist(xy[5], xy[6])/torso > self.c['side_width_ratio']:
                return self._missing('当前更接近正面视角，请转身让身体侧面对准镜头', now)
        center = tuple(float(v) for v in hip)
        if self.center is not None and math.dist(center, self.center) > max(torso*1.1, 90):
            self._clear_attempt()
            self.center = center
            return self._missing('人物位置变化较大，请先站直重新开始', now)
        self.center = center
        self.last_valid = now
        if self.side is not None and self.side != side:
            self.filtered = None
        self.side = side
        raw_knee = joint_angle(hip, knee, ankle)
        raw_lean = math.degrees(math.atan2(abs(sh[0]-hip[0]), hip[1]-sh[1]))
        if self.filtered is None:
            measured_knee, lean = raw_knee, raw_lean
        else:
            alpha = 1-math.exp(-(now-self.filter_time)/self.c['smoothing_time_seconds'])
            measured_knee = self.filtered[0]+alpha*(raw_knee-self.filtered[0])
            lean = self.filtered[1]+alpha*(raw_lean-self.filtered[1])
        self.filtered = measured_knee, lean
        self.filter_time = now
        if measured_knee >= self.c['stand_knee_angle']:
            if self.stand_since is None:
                self.stand_since = now
        else:
            self.stand_since = None
        stand_held = self.stand_since is not None and now-self.stand_since >= self.c['stand_hold_seconds']
        if not self.armed:
            if stand_held:
                self.armed = True
                self.phase = 'standing'
                self.neutral_hip_y = float(hip[1])
                self.neutral_leg_length = math.dist(hip, knee)+math.dist(knee, ankle)
                self.neutral_knee = measured_knee
            return self._status('准备完成，可以开始下蹲' if self.armed else '先站直并保持片刻，建立动作起点', measured_knee, lean, True)
        if self.started is None:
            self.phase = 'standing'
            if measured_knee >= self.c['stand_knee_angle']:
                self.neutral_hip_y = float(hip[1])
                self.neutral_leg_length = math.dist(hip, knee)+math.dist(knee, ankle)
                self.neutral_knee = measured_knee
            if measured_knee > self.c['start_knee_angle']:
                return self._status('保持侧身，准备下蹲', measured_knee, lean, True)
            self.started = now
            self.phase = 'moving'
        self.min_knee = min(self.min_knee, measured_knee)
        if self.neutral_hip_y is not None:
            self.max_hip_drop = max(self.max_hip_drop, float(hip[1])-self.neutral_hip_y)
        self.max_lean = max(self.max_lean, lean)
        if measured_knee <= self.c['target_knee_angle']:
            if self.depth_since is None:
                self.depth_since = now
            if now-self.depth_since >= self.c['depth_hold_seconds']:
                self.depth_reached = True
        else:
            self.depth_since = None
        if lean > self.c['max_torso_lean']:
            if self.lean_since is None:
                self.lean_since = now
            if now-self.lean_since >= self.c['lean_hold_seconds']:
                self.lean_flag = True
        else:
            self.lean_since = None
        duration = now-self.started
        if duration > self.c['max_rep_seconds']:
            self._clear_attempt()
            return self._status('动作等待超时，请先站直重新开始', measured_knee, lean, True)
        if stand_held:
            if (self.neutral_leg_length is not None and
                (self.max_hip_drop < self.c.get('minimum_hip_drop_ratio', .12)*self.neutral_leg_length
                 or self.neutral_knee-self.min_knee < self.c.get('minimum_knee_excursion', 20))):
                self._clear_attempt()
                self.armed = True
                self.phase = 'standing'
                return self._status('未形成明显下蹲，仅姿态波动，本次不计数', measured_knee, lean, True)
            reasons = []
            if not self.depth_reached:
                reasons.append('下蹲幅度未达到设定条件')
            if self.lean_flag:
                reasons.append('躯干倾斜超过设定范围')
            if duration < self.c['min_rep_seconds']:
                reasons.append('动作过快或幅度抖动')
            self.total += 1
            if reasons:
                self.adjust += 1
            else:
                self.passed += 1
            self.last_result = {'rep': self.total, 'passed': not reasons, 'reasons': reasons,
                                'minimum_knee_angle': round(self.min_knee, 1),
                                'maximum_torso_lean': round(self.max_lean, 1),
                                'hip_drop_ratio': round(self.max_hip_drop/max(1,self.neutral_leg_length or 1),3),
                                'duration_seconds': round(duration, 2)}
            self.history.append(self.last_result)
            self.history = self.history[-20:]
            self._clear_attempt()
            self.armed = True
            self.phase = 'standing'
            return self._status('本次达到设定条件' if not reasons else '本次待调整：'+'；'.join(reasons), measured_knee, lean, True)
        self.phase = 'bottom' if measured_knee <= self.c['target_knee_angle'] else ('rising' if self.depth_reached else 'moving')
        message = '已达到目标幅度，请平稳起身' if self.depth_reached else '继续平稳下蹲，达到设定幅度'
        if lean > self.c['max_torso_lean']:
            message = '躯干倾斜超过设定范围，请调整姿态'
        return self._status(message, measured_knee, lean, True)
