"""Confidence-gated frontal shoulder-press analysis for COCO-17 skeletons.

All thresholds describe this configurable demo, not universal exercise standards.
Only a bottom -> overhead top -> bottom cycle completes a repetition.
"""
from dataclasses import dataclass
import math


@dataclass
class Settings:
    keypoint_confidence: float = .5
    bottom_min_deg: float = 60
    bottom_max_deg: float = 115
    top_min_deg: float = 145
    top_hold_s: float = .05
    top_wrist_raise_ratio: float = .25
    top_elbow_raise_ratio: float = 0.
    min_rom_deg: float = 65
    asymmetry_deg: float = 20
    trunk_lean_deg: float = 12
    smooth_tau_s: float = .10
    setup_hold_s: float = .35
    endpoint_hold_s: float = .12
    warning_hold_s: float = .4
    signal_gap_s: float = .5
    lost_reset_s: float = .25
    min_rep_s: float = 1.5
    max_rep_s: float = 20
    up_min_s: float = .6
    up_max_s: float = 3.5
    down_min_s: float = .8
    down_max_s: float = 4
    min_front_ratio: float = .45
    press_wrist_drop_ratio: float = .15
    press_elbow_drop_ratio: float = .35

    def __post_init__(self):
        if not 0 < self.keypoint_confidence <= 1:
            raise ValueError("keypoint_confidence must be in (0, 1]")
        if not 0 < self.bottom_min_deg < self.bottom_max_deg < self.top_min_deg <= 180:
            raise ValueError("Require bottom_min < bottom_max < top_min <= 180")
        for name in ("smooth_tau_s", "setup_hold_s", "endpoint_hold_s", "top_hold_s", "warning_hold_s",
                     "signal_gap_s", "lost_reset_s", "min_rep_s", "max_rep_s",
                     "up_min_s", "up_max_s", "down_min_s", "down_max_s"):
            if getattr(self, name) <= 0:
                raise ValueError(name + " must be positive")
        if self.min_rep_s >= self.max_rep_s or self.up_min_s >= self.up_max_s or self.down_min_s >= self.down_max_s:
            raise ValueError("Duration minima must be less than maxima")
        if not 0 < self.top_wrist_raise_ratio <= 1 or not 0 <= self.top_elbow_raise_ratio <= 1:
            raise ValueError("Invalid overhead height ratios")
        if not 0 <= self.press_wrist_drop_ratio <= 1 or not 0 <= self.press_elbow_drop_ratio <= 1:
            raise ValueError("Invalid press preparation height ratios")


def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def select_primary_person(people):
    """Choose the highest detector confidence, irrespective of list order.

    Do not substitute a lower-ranked skeleton if the winner's joints are hidden.
    The winner must still pass the usual keypoint confidence gates.
    """
    candidates = [p for p in people if isinstance(p.get("score"), (int, float))
                  and math.isfinite(p["score"]) and 0 < p["score"] <= 1]
    return max(candidates, key=lambda p: p["score"], default=None)


def valid_box(box):
    return (box is not None and len(box) == 4 and all(math.isfinite(v) for v in box)
            and box[2] > box[0] and box[3] > box[1])


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    return overlap/(area_a+area_b-overlap)


def angle(a, b, c):
    u, v = (a[0]-b[0], a[1]-b[1]), (c[0]-b[0], c[1]-b[1])
    den = math.hypot(*u)*math.hypot(*v)
    if den < 1e-8:
        raise ValueError("Degenerate limb")
    return math.degrees(math.acos(max(-1, min(1, (u[0]*v[0]+u[1]*v[1])/den))))


MESSAGES = {
    "asymmetry": "左右手臂不同步，请尽量同时推起和下放",
    "trunk_lean": "躯干在画面中倾斜，请保持身体稳定",
    "low_rom": "本次肘部活动幅度偏小，请按舒适范围完成动作",
    "fast_up": "推起过快，尝试平稳发力",
    "slow_up": "推起时间较长，请检查负重与节奏",
    "fast_down": "下放过快，请控制回落速度",
    "slow_down": "下放时间较长，请保持稳定节奏",
    "partial": "未到达顶部便回落，本次未计数",
    "timeout": "动作中断或停留过久，请回到准备姿势",
}


class ShoulderAnalyzer:
    def __init__(self, settings=None):
        self.cfg = settings or Settings()
        self.reset()

    def reset(self):
        self.active = False
        self.reps = []
        self.partial_count = 0
        self.last_rep = None
        self.last_time = None
        self.last_valid = None
        self.last_center = None
        self.last_scale = None
        self.last_target_box = None
        self.smoothed = None
        self.metrics = {}
        self.warning_since = {}
        self.live_warnings = []
        self.last_event = "请点击开始训练"
        self._clear_cycle()

    def _clear_cycle(self):
        self.phase = "setup"
        self.holds = {}
        self.start_time = None
        self.top_time = None
        self.down_start = None
        self.minimum = [180., 180.]
        self.maximum = [0., 0.]
        self.max_difference = 0.
        self.cycle_issues = set()
        self.bottom_minimum = None

    def set_active(self, active):
        self.active = bool(active)
        self._clear_cycle()
        self.smoothed = None
        self.warning_since = {}
        self.live_warnings = []
        self.last_event = "双臂弯曲，手腕保持在肩部附近或上方，准备推肩" if active else "训练已暂停"

    def _held(self, name, condition, now, duration):
        if not condition:
            self.holds.pop(name, None)
            return False
        self.holds.setdefault(name, now)
        return now-self.holds[name] >= duration

    def _reject(self, reason, now):
        # Any uncertain frame invalidates pending endpoint confirmation. A longer
        # gap discards the unfinished repetition so occlusion cannot bridge reps.
        self.holds.clear()
        self.warning_since.clear()
        self.live_warnings = []
        self.metrics = {}
        if self.last_valid is None or now-self.last_valid >= self.cfg.lost_reset_s:
            self._clear_cycle()
            self.smoothed = None
            self.last_center = None
            self.last_target_box = None
        return self.snapshot(reason)

    def snapshot(self, signal="ok"):
        phase_text = {"setup": "准备", "bottom": "底部就位", "raising": "正在推起",
                      "top": "顶部到位", "lowering": "控制下放"}[self.phase]
        return {"active": self.active, "phase": self.phase, "phase_text": phase_text,
                "count": len(self.reps), "partial_count": self.partial_count,
                "signal": signal, "metrics": dict(self.metrics),
                "warnings": list(self.live_warnings), "message": self.last_event,
                "last_rep": self.last_rep, "recent_reps": self.reps[-10:]}

    def update(self, people, now):
        if not math.isfinite(now):
            raise ValueError("Timestamp must be finite")
        dt = now-self.last_time if self.last_time is not None else 0
        if self.last_time is not None and (dt <= 0 or dt > self.cfg.signal_gap_s):
            self._clear_cycle()
            self.smoothed = None
        self.last_time = now
        target = select_primary_person(people)
        if target is None:
            return self._reject("no_person", now)
        target_box = target.get("bbox")
        if valid_box(target_box):
            if self.last_target_box is not None and box_iou(target_box, self.last_target_box) < .2:
                self._clear_cycle()
                self.last_center = None
                self.smoothed = None
                self.last_event = "跟随目标已切换，请重新保持准备姿势"
            self.last_target_box = list(target_box)
        pts = target["keypoints"]
        if len(pts) != 17 or any(len(p) != 3 for p in pts):
            return self._reject("invalid_pose", now)
        required = (5, 6, 7, 8, 9, 10)
        if any(not all(math.isfinite(float(v)) for v in pts[i]) or pts[i][2] < self.cfg.keypoint_confidence for i in required):
            return self._reject("low_confidence", now)
        shoulder_width = distance(pts[5], pts[6])
        center = [(pts[5][j]+pts[6][j])/2 for j in (0, 1)]
        hips_visible = all(all(math.isfinite(float(v)) for v in pts[i]) and pts[i][2] >= self.cfg.keypoint_confidence for i in (11, 12))
        hips = [(pts[11][j]+pts[12][j])/2 for j in (0, 1)] if hips_visible else None
        scale = distance(center, hips) if hips else shoulder_width*1.7
        if shoulder_width < 4 or scale < 8:
            return self._reject("invalid_pose", now)
        if shoulder_width/scale < self.cfg.min_front_ratio:
            return self._reject("face_camera", now)
        if self.last_center is not None and (distance(center, self.last_center) > .8*scale or
                max(scale/self.last_scale, self.last_scale/scale) > 1.6):
            self._clear_cycle()
            self.smoothed = None
        self.last_center, self.last_scale = center, scale
        try:
            raw = [angle(pts[s], pts[e], pts[w]) for s, e, w in ((5, 7, 9), (6, 8, 10))]
            if any(min(distance(pts[s], pts[e]), distance(pts[e], pts[w])) < .10*scale for s, e, w in ((5, 7, 9), (6, 8, 10))):
                return self._reject("invalid_pose", now)
        except ValueError:
            return self._reject("invalid_pose", now)
        alpha = 1-math.exp(-max(0, dt)/self.cfg.smooth_tau_s)
        self.smoothed = raw if self.smoothed is None else [old+alpha*(new-old) for old, new in zip(self.smoothed, raw)]
        left, right = self.smoothed
        # Shoulder press gates distinguish overhead motion from elbow curls.
        press_position = all(pts[w][1] <= pts[s][1]+self.cfg.press_wrist_drop_ratio*scale
                             and pts[e][1] <= pts[s][1]+self.cfg.press_elbow_drop_ratio*scale
                             for s, e, w in ((5, 7, 9), (6, 8, 10)))
        overhead = all(pts[w][1] < pts[s][1]-self.cfg.top_wrist_raise_ratio*scale
                       and pts[e][1] <= pts[s][1]-self.cfg.top_elbow_raise_ratio*scale
                       for s, e, w in ((5, 7, 9), (6, 8, 10)))
        bottom = press_position and all(self.cfg.bottom_min_deg <= a <= self.cfg.bottom_max_deg for a in self.smoothed)
        top = overhead and min(self.smoothed) >= self.cfg.top_min_deg
        lean = math.degrees(math.atan2(abs(center[0]-hips[0]), max(1, hips[1]-center[1]))) if hips else None
        self.metrics = {"left_elbow_deg": round(left, 1), "right_elbow_deg": round(right, 1),
                        "difference_deg": round(abs(left-right), 1),
                        "trunk_lean_deg": round(lean, 1) if lean is not None else None,
                        "hips_visible": hips_visible, "overhead": overhead,
                        "confidence": round(min(pts[i][2] for i in required), 3)}
        self.last_valid = now
        if not self.active:
            return self.snapshot()
        issues = {"asymmetry": abs(left-right) > self.cfg.asymmetry_deg,
                  "trunk_lean": lean is not None and lean > self.cfg.trunk_lean_deg}
        self.live_warnings = []
        for key, bad in issues.items():
            if self._held("warning_"+key, bad, now, self.cfg.warning_hold_s):
                self.live_warnings.append(MESSAGES[key])
                if self.phase not in ("setup", "bottom"):
                    self.cycle_issues.add(key)
        if self.start_time is not None and now-self.start_time > self.cfg.max_rep_s:
            self._clear_cycle()
            self.last_event = MESSAGES["timeout"]
        if self.phase == "setup":
            if self._held("setup", bottom, now, self.cfg.setup_hold_s):
                self.phase = "bottom"
                self.bottom_minimum = list(self.smoothed)
                self.last_event = "准备完成，请平稳推起至头顶"
        elif self.phase == "bottom":
            if bottom:
                self.bottom_minimum = list(self.smoothed) if self.bottom_minimum is None else [min(a, b) for a, b in zip(self.bottom_minimum, self.smoothed)]
            if not press_position:
                self._clear_cycle()
                self.last_event = "请抬起双肘，回到推肩准备姿势"
            elif max(self.smoothed) > self.cfg.bottom_max_deg+5:
                self.phase = "raising"
                self.start_time = now
                self.minimum = list(self.bottom_minimum or self.smoothed)
                self.maximum = list(self.smoothed)
                self.last_event = "平稳推起，双手向头顶移动"
        else:
            if not press_position:
                self._clear_cycle()
                self.last_event = "手臂离开推肩位置，本次未完成动作已取消"
                return self.snapshot("press_position")
            self.minimum = [min(a, b) for a, b in zip(self.minimum, self.smoothed)]
            self.maximum = [max(a, b) for a, b in zip(self.maximum, self.smoothed)]
            self.max_difference = max(self.max_difference, abs(left-right))
            self.metrics["current_rom_deg"] = [round(b-a, 1) for a, b in zip(self.minimum, self.maximum)]
            if self.phase == "raising":
                if self._held("top", top, now, self.cfg.top_hold_s):
                    self.phase = "top"
                    self.top_time = now
                    self.last_event = "顶部到位，请控制下放"
                elif self._held("partial", bottom, now, self.cfg.endpoint_hold_s):
                    self.partial_count += 1
                    self._clear_cycle()
                    self.phase = "bottom"
                    self.bottom_minimum = list(self.smoothed)
                    self.last_event = MESSAGES["partial"]
            elif self.phase == "top":
                if min(self.smoothed) < self.cfg.top_min_deg-8:
                    self.phase = "lowering"
                    self.down_start = now
            elif self.phase == "lowering":
                if self._held("finish", bottom, now, self.cfg.endpoint_hold_s):
                    self._finish(now)
        return self.snapshot()

    def _finish(self, now):
        duration = now-self.start_time
        if duration < self.cfg.min_rep_s:
            self.last_event = "动作过快，本次未计数；请稳定后重试"
            self._clear_cycle()
            self.phase = "bottom"
            return
        # Top hold is excluded from down movement duration, but included in total.
        up = self.top_time-self.start_time
        down = now-self.down_start
        rom = [b-a for a, b in zip(self.minimum, self.maximum)]
        flags = set(self.cycle_issues)
        if min(rom) < self.cfg.min_rom_deg:
            flags.add("low_rom")
        if up < self.cfg.up_min_s: flags.add("fast_up")
        if up > self.cfg.up_max_s: flags.add("slow_up")
        if down < self.cfg.down_min_s: flags.add("fast_down")
        if down > self.cfg.down_max_s: flags.add("slow_down")
        record = {"rep": len(self.reps)+1, "duration_s": round(duration, 2),
                  "up_s": round(up, 2), "down_s": round(down, 2),
                  "left_rom_deg": round(rom[0], 1), "right_rom_deg": round(rom[1], 1),
                  "max_difference_deg": round(self.max_difference, 1),
                  "issue_codes": sorted(flags), "feedback": [MESSAGES[k] for k in sorted(flags)],
                  "within_demo_rules": not flags}
        self.reps.append(record)
        self.last_rep = record
        self.last_event = "本次完成，继续保持" if not flags else record["feedback"][0]
        self._clear_cycle()
        self.phase = "bottom"
        self.bottom_minimum = list(self.smoothed)
