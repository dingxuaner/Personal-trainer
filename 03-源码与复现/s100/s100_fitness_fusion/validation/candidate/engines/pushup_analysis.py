"""Analyze one side-view COCO-17 skeleton over time."""

from dataclasses import dataclass, fields
import math

import numpy as np


# The indices on each side are shoulder, elbow, wrist, hip and ankle.
SIDES = {"left": (5, 7, 9, 11, 15), "right": (6, 8, 10, 12, 16)}
MESSAGES = {
    "shallow": "下放不足",
    "uncertain_depth": "最低位置关键点不稳定，无法确认下放幅度，请调整相机角度",
    "uncertain_pose": "手臂关键点几何变化过大，本次姿态需复核，请改善侧面拍摄角度",
    "incomplete": "撑起不足，未回到上撑",
    "sag": "塌腰，收紧躯干并抬髋",
    "pike": "撅臀，降低髋部",
    "fast": "动作过快",
    "slow": "动作过慢或停顿过久",
}


@dataclass(frozen=True)
class Rules:
    confidence: float = 0.5
    top_deg: float = 160
    start_deg: float = 145
    bottom_deg: float = 100
    max_hip_offset: float = 0.075
    max_body_tilt_deg: float = 32
    hold_s: float = 0.10
    fault_hold_s: float = 0.15
    smoothing_s: float = 0.07
    lost_s: float = 0.45
    min_rep_s: float = 0.65
    max_rep_s: float = 8.0
    timeout_s: float = 12.0
    min_limb_consistency: float = .4

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} must be a positive finite number")
        if not self.bottom_deg < self.start_deg < self.top_deg <= 180:
            raise ValueError("Expected bottom_deg < start_deg < top_deg <= 180")
        if not self.min_rep_s < self.max_rep_s < self.timeout_s:
            raise ValueError("Expected min_rep_s < max_rep_s < timeout_s")
        if self.confidence > 1 or self.max_hip_offset >= 1 or self.max_body_tilt_deg >= 90 or self.min_limb_consistency>=1:
            raise ValueError("Check confidence, max_hip_offset and max_body_tilt_deg")


def measure(person, side, width, height, rules):
    indices = list(SIDES[side])
    xy = person["xy"][indices]
    confidence = person["confidence"][indices]
    if not np.isfinite(xy).all() or not np.all(confidence >= rules.confidence):
        return None
    if (xy < 0).any() or (xy >= (width, height)).any():
        return None
    shoulder, elbow, wrist, hip, ankle = xy
    axis = ankle - shoulder
    dx, dy = map(float, axis)
    length = math.hypot(dx, dy)
    if length < max(45, 0.08 * width):
        return None
    if math.degrees(math.atan2(abs(dy), abs(dx))) > rules.max_body_tilt_deg:
        return None
    # Reject a folded pose and require the supporting wrist below the shoulder.
    hip_along_axis = float(np.dot(hip - shoulder, axis)) / length**2
    if not 0.20 < hip_along_axis < 0.75 or wrist[1] < shoulder[1]-.05*length:
        return None

    upper_arm = shoulder - elbow
    forearm = wrist - elbow
    if min(math.hypot(*upper_arm), math.hypot(*forearm)) < max(8, 0.02 * length):
        return None
    dot = float(np.dot(upper_arm, forearm))
    cross = float(upper_arm[0] * forearm[1] - upper_arm[1] * forearm[0])
    elbow_deg = math.degrees(math.atan2(abs(cross), dot))
    # Signed perpendicular distance normalized by body length. Positive is down.
    hip_x, hip_y = map(float, hip - shoulder)
    hip_offset = (dx * hip_y - dy * hip_x) * math.copysign(1, dx) / length**2
    return elbow_deg, hip_offset, float(np.min(confidence))


class PushupAnalyzer:
    def __init__(self, rules):
        self.rules = rules
        self.reset()

    def reset(self):
        self.total = self.passed = 0
        self.uncertain = 0
        self.last_rep = None
        self.last_seen = None
        self.side = None
        self.elbow = self.hip = None
        self.phase = "setup"
        self.top_since = self.bottom_since = None
        self.left_top_at = self.started = None
        self.lowest_angle = None
        self.depth_reached = False
        self.fault_since = None
        self.fault = None
        self.issues = set()
        self.limb_samples = []

    def status(self, feedback, visible=True):
        return {
            "phase": self.phase if visible else "setup",
            "feedback": feedback,
            "elbow": round(self.elbow, 1) if visible and self.elbow is not None else None,
            "hip_percent": round(self.hip * 100, 1) if visible and self.hip is not None else None,
            "side": self.side if visible else None,
            "total": self.total,
            "passed": self.passed,
            "adjust": self.total - self.passed-self.uncertain,
            "uncertain": self.uncertain,
            "last_rep": self.last_rep,
        }

    def clear_tracking(self):
        self.phase = "setup"
        self.side = None
        self.last_seen = None
        self.elbow = self.hip = None
        self.top_since = self.bottom_since = None
        self.left_top_at = self.started = None
        self.fault_since = self.fault = None

    def missing(self, now, feedback):
        self.top_since = self.bottom_since = None
        self.fault_since = self.fault = None
        if self.last_seen is not None and now - self.last_seen > self.rules.lost_s:
            self.clear_tracking()
        return self.status(feedback, visible=False)

    def finish(self, now, incomplete=False):
        duration = now - self.started
        if duration < self.rules.min_rep_s:
            # A sub-minimum excursion can be a pose-estimator spike. Do not turn
            # it into an extra bad repetition in an otherwise static pose.
            self.clear_tracking()
            return False
        if incomplete:
            self.issues.add("incomplete")
        if not self.depth_reached:
            self.issues.add("uncertain_depth" if self.lowest_angle <= self.rules.bottom_deg else "shallow")
        if duration < self.rules.min_rep_s:
            self.issues.add("fast")
        if duration > self.rules.max_rep_s:
            self.issues.add("slow")
        consistency = None
        if len(self.limb_samples)>=5:
            samples=np.asarray(self.limb_samples)
            low,high=np.percentile(samples,[10,90],axis=0)
            consistency=float(np.min(low/np.maximum(high,1e-6)))
            if consistency<self.rules.min_limb_consistency:
                self.issues.add('uncertain_pose')
        self.total += 1
        self.passed += not self.issues
        uncertain = any(code.startswith('uncertain_') for code in self.issues)
        self.uncertain += uncertain
        self.last_rep = {
            "number": self.total,
            "passed": not self.issues,
            "assessment": 'uncertain' if uncertain else ('pass' if not self.issues else 'adjust'),
            "issues": [message for code, message in MESSAGES.items() if code in self.issues],
            "min_elbow": round(self.lowest_angle, 1),
            "duration": round(duration, 2),
            "limb_consistency": None if consistency is None else round(consistency,3),
        }
        self.started = self.left_top_at = None
        self.bottom_since = self.fault_since = self.fault = None
        self.phase = "setup" if incomplete else "top"
        self.top_since = None
        return True

    def update(self, people, width, height, now):
        rules = self.rules
        if self.last_seen is not None and now - self.last_seen > rules.lost_s:
            self.clear_tracking()
        if len(people) != 1:
            text = "请让一人留在画面中" if people else "请从侧面入镜并露出全身"
            return self.missing(now, text)

        if self.side is None:
            options = [(side, measure(people[0], side, width, height, rules)) for side in SIDES]
            options = [(side, result) for side, result in options if result is not None]
            if not options:
                return self.missing(now, "请侧对相机，露出肩、肘、腕、髋和脚踝")
            self.side, measurement = max(options, key=lambda option: option[1][2])
        else:
            measurement = measure(people[0], self.side, width, height, rules)
            if measurement is None:
                return self.missing(now, "骨架有遮挡，请露出靠近相机一侧的全身")

        elbow, hip, _ = measurement
        if self.last_seen is None:
            self.elbow, self.hip = elbow, hip
        else:
            alpha = -math.expm1(-(now - self.last_seen) / rules.smoothing_s)
            self.elbow += alpha * (elbow - self.elbow)
            self.hip += alpha * (hip - self.hip)
        self.last_seen = now

        at_top = self.elbow >= rules.top_deg
        if at_top:
            if self.top_since is None:
                self.top_since = now
        else:
            self.top_since = None
        stable_top = self.top_since is not None and now - self.top_since >= rules.hold_s

        if self.phase == "setup":
            if stable_top:
                self.phase = "top"
            else:
                return self.status("请伸直手臂，保持上撑姿势")
        if self.phase == "top":
            if at_top:
                self.left_top_at = None
            elif self.left_top_at is None:
                self.left_top_at = now
            if self.elbow > rules.start_deg:
                return self.status("保持身体成直线，开始下放")
            self.phase = "moving"
            self.started = self.left_top_at
            self.lowest_angle = self.elbow
            self.depth_reached = False
            self.issues.clear()
            self.limb_samples = []

        sh_i,el_i,wr_i,_,ank_i=SIDES[self.side]
        points=people[0]['xy']
        body_length=max(1.,float(np.linalg.norm(points[ank_i]-points[sh_i])))
        self.limb_samples.append([float(np.linalg.norm(points[sh_i]-points[el_i]))/body_length,
                                  float(np.linalg.norm(points[wr_i]-points[el_i]))/body_length])
        self.lowest_angle = min(self.lowest_angle, self.elbow)
        if self.elbow <= rules.bottom_deg:
            if self.bottom_since is None:
                self.bottom_since = now
            if now - self.bottom_since >= rules.hold_s:
                self.depth_reached = True
        else:
            self.bottom_since = None

        fault = None
        if self.hip > rules.max_hip_offset:
            fault = "sag"
        elif self.hip < -rules.max_hip_offset:
            fault = "pike"
        if fault != self.fault:
            self.fault = fault
            self.fault_since = now
        if fault and now - self.fault_since >= rules.fault_hold_s:
            self.issues.add(fault)

        if stable_top:
            if not self.finish(now):
                return self.status('动作过快或关键点抖动，本次未计数；请重新保持上撑')
            return self.status("本次合格" if self.last_rep["passed"] else "本次需调整")
        if now - self.started >= rules.timeout_s:
            self.finish(now, incomplete=True)
            return self.status(MESSAGES["incomplete"])
        if fault:
            return self.status(MESSAGES[fault])
        return self.status("回到上撑位置" if self.depth_reached else "继续下放")
