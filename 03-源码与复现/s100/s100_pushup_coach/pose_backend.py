"""Use the installed official S100 model, without a dependency on /root demos."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

SAMPLE = Path('/app/pydev_demo/04_pose_sample/01_ultralytics_yolo11_pose/ultralytics_yolo11_pose.py')
MODEL = '/opt/hobot/model/s100/basic/yolo11n_pose_nashe_640x640_nv12.hbm'
EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
         (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]


class PoseBackend:
    def __init__(self):
        if not SAMPLE.is_file() or not Path(MODEL).is_file():
            raise FileNotFoundError('Official S100 YOLO11 Pose sample/model is missing')
        sys.path.insert(0, '/app/pydev_demo')
        spec = importlib.util.spec_from_file_location('official_s100_pose', SAMPLE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.YoloV11_Pose(SimpleNamespace(model_path=MODEL, score_thres=0.4))
        self.model.nms_thresh = 0.45
        self.model.set_scheduling_params(priority=0, bpu_cores=[0])

    def infer(self, frame):
        result = self.model.post_process(self.model.forward(self.model.pre_process(frame)), *frame.shape[:2])
        _, scores, boxes, points, logits = result
        people = []
        for score, box, xy, logit in zip(scores, boxes, points, logits):
            confidence = 1/(1+np.exp(-np.clip(logit.reshape(17), -80, 80)))
            people.append({'score': float(score), 'box': box, 'xy': xy, 'confidence': confidence})
        return people


def draw_people(frame, people, confidence_threshold):
    for person in people:
        xy = np.rint(person['xy']).astype(int)
        visible = person['confidence'] >= confidence_threshold
        for a, b in EDGES:
            if visible[a] and visible[b]:
                cv2.line(frame, tuple(xy[a]), tuple(xy[b]), (80,220,80), 3, cv2.LINE_AA)
        for point, show in zip(xy, visible):
            if show:
                cv2.circle(frame, tuple(point), 4, (0,240,255), -1, cv2.LINE_AA)
