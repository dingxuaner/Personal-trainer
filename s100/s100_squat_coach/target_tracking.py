"""Confidence filtering and conservative single-trainer association.

Uses boxes and pose geometry, not face recognition or person re-identification.
An established target is never replaced automatically after disappearance.
"""
import math

TORSO = (5, 6, 11, 12)
SIDES = ((5, 11, 13, 15), (6, 12, 14, 16))


def iou(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    area_a = max(0., a[2]-a[0])*max(0., a[3]-a[1])
    area_b = max(0., b[2]-b[0])*max(0., b[3]-b[1])
    return intersection / max(1., area_a+area_b-intersection)


class TargetSelector:
    def __init__(self, config):
        self.c = config
        if not 0 < config['person_confidence'] < 1:
            raise ValueError('person_confidence must be between zero and one')
        for key in ('target_acquire_seconds', 'target_match_max_gap_seconds'):
            if config[key] <= 0:
                raise ValueError(key+' must be positive')
        self.reset()

    def reset(self):
        self.target = None
        self.pending = None
        self.pending_since = None
        self.pending_seen = None
        self.last_seen = None
        self.previous_time = None

    def _valid(self, person, size):
        try:
            if not math.isfinite(person['score']) or person['score'] < self.c['person_confidence']:
                return False
            box = person['box']
            if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
                return False
            if box[2]-box[0] < 20 or box[3]-box[1] < 40:
                return False
            if len(person['xy']) != 17 or len(person['confidence']) != 17:
                return False
            if not all(math.isfinite(float(v)) for p in person['xy'] for v in p):
                return False
            if not all(math.isfinite(float(v)) for v in person['confidence']):
                return False
            return any(person['confidence'][i] >= self.c['keypoint_confidence'] for i in TORSO)
        except (KeyError, TypeError, ValueError):
            return False

    def _can_acquire(self, person, size):
        width, height = size
        return any(all(person['confidence'][i] >= self.c['keypoint_confidence']
                       and 8 <= person['xy'][i][0] < width-8
                       and 8 <= person['xy'][i][1] < height-8 for i in side) for side in SIDES)

    @staticmethod
    def _snapshot(person):
        return {'score': float(person['score']), 'box': tuple(float(x) for x in person['box']),
                'xy': [tuple(float(v) for v in p) for p in person['xy']],
                'confidence': [float(v) for v in person['confidence']]}

    def _match_cost(self, old, new):
        a, b = old['box'], new['box']
        area_a = max(1., (a[2]-a[0])*(a[3]-a[1]))
        area_b = max(1., (b[2]-b[0])*(b[3]-b[1]))
        if not .3 <= area_b/area_a <= 3.3:
            return None
        common = [i for i in TORSO if min(old['confidence'][i], new['confidence'][i]) >= self.c['keypoint_confidence']]
        if not common:
            return None
        scale = max(80., math.hypot(a[2]-a[0], a[3]-a[1]))
        distance = sum(math.dist(old['xy'][i], new['xy'][i]) for i in common)/len(common)/scale
        overlap = iou(a, b)
        if distance > self.c['target_max_pose_distance']:
            return None
        if overlap < self.c['target_min_iou'] and distance > .08:
            return None
        return .7*distance + .3*(1-overlap)

    def _associate(self, previous, candidates):
        matches = []
        for p in candidates:
            cost = self._match_cost(previous, p)
            if cost is not None:
                matches.append((cost, p))
        matches.sort(key=lambda x: x[0])
        if not matches:
            return None, False
        if len(matches) > 1 and matches[1][0]-matches[0][0] < self.c['target_ambiguity_margin']:
            return None, True
        return matches[0][1], False

    def _result(self, person, count, accepted, message, state):
        return person, {'target_state': state, 'target_feedback': message,
                        'target_locked': self.target is not None,
                        'target_confidence': None if person is None else round(float(person['score']), 3),
                        'detections': count, 'accepted_detections': accepted,
                        'ignored_detections': count-(1 if person is not None else 0)}

    def update(self, people, image_size, now):
        if self.previous_time is not None and now < self.previous_time:
            raise ValueError('Time must be monotonic')
        self.previous_time = now
        candidates = [p for p in people if self._valid(p, image_size)]
        if self.target is not None:
            # After a long gap geometry alone cannot verify identity. Require an
            # explicit user action, rather than adopting a passerby.
            if now-self.last_seen > self.c['target_match_max_gap_seconds']:
                return self._result(None, len(people), len(candidates), '训练者丢失较久，请回到画面后点击“重新选择训练者”', 'lost')
            match, ambiguous = self._associate(self.target, candidates)
            if match is None:
                message = '人物交叉或目标不明确，暂停分析，保留原训练者' if ambiguous else '训练者暂时不可见或置信度不足，暂停分析'
                return self._result(None, len(people), len(candidates), message, 'ambiguous' if ambiguous else 'missing')
            self.target = self._snapshot(match)
            self.last_seen = now
            return self._result(match, len(people), len(candidates), '已锁定训练者，其他检测结果不参与动作分析', 'locked')
        eligible = [p for p in candidates if self._can_acquire(p, image_size)]
        if not eligible:
            self.pending = self.pending_since = self.pending_seen = None
            return self._result(None, len(people), len(candidates), '等待置信度足够且肩、髋、膝、踝完整可见的训练者', 'waiting')
        if self.pending is not None and now-self.pending_seen <= self.c['target_match_max_gap_seconds']:
            match, ambiguous = self._associate(self.pending, eligible)
            if ambiguous:
                self.pending = self.pending_since = self.pending_seen = None
                return self._result(None, len(people), len(candidates), '候选人物重叠，请训练者与其他人拉开距离', 'acquiring')
        else:
            match = None
        if match is None:
            # The strongest candidate must stay visible for a minimum duration;
            # later confidence fluctuations do not change the chosen candidate.
            match = max(eligible, key=lambda p: (float(p['score']),
                        sum(float(p['confidence'][i]) for i in TORSO)))
            self.pending_since = now
        self.pending = self._snapshot(match)
        self.pending_seen = now
        if now-self.pending_since < self.c['target_acquire_seconds']:
            return self._result(None, len(people), len(candidates), '正在确认训练者，请保持全身可见', 'acquiring')
        self.target = self.pending
        self.last_seen = now
        return self._result(match, len(people), len(candidates), '已锁定训练者，其他检测结果不参与动作分析', 'locked')
