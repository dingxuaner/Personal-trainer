"""Adapter for the already installed D-Robotics S100 YOLO11 Pose sample.

No dependency on /root or MediaPipe. Coordinates remain in original image pixels.
"""
import importlib.util
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
         "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
         "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
         "right_knee", "left_ankle", "right_ankle"]
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6),
         (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]


class PoseBackend:
    def __init__(self, config):
        path = Path(config["sample_path"])
        if not path.is_file() or not Path(config["model_path"]).is_file():
            raise FileNotFoundError("S100 官方姿态脚本或 HBM 模型不存在，请检查 config.json")
        # The official sample imports utils from /app/pydev_demo.
        sys.path.insert(0, str(path.parents[2]))
        spec = importlib.util.spec_from_file_location("fusion_s100_yolo11", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.YoloV11_Pose(SimpleNamespace(
            model_path=config["model_path"], score_thres=config["score_threshold"]))
        self.model.nms_thresh = 0.45
        self.model.set_scheduling_params(priority=0, bpu_cores=[config["bpu_core"]])

    def infer(self, frame):
        start = perf_counter()
        inputs = self.model.pre_process(frame)
        pre = perf_counter()
        output = self.model.forward(inputs)
        infer = perf_counter()
        _, scores, boxes, points, logits = self.model.post_process(output, *frame.shape[:2])
        end = perf_counter()
        people = []
        for score, box, xy, raw in zip(scores, boxes, points, logits):
            confidence = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(raw).reshape(17), -80, 80)))
            people.append({"score": float(score), "bbox": np.asarray(box).tolist(),
                           "keypoints": np.column_stack((np.asarray(xy).reshape(17, 2), confidence)).tolist()})
        return people, {"preprocess_ms": (pre-start)*1000,
                        "inference_ms": (infer-pre)*1000,
                        "postprocess_ms": (end-infer)*1000,
                        "total_ms": (end-start)*1000}
