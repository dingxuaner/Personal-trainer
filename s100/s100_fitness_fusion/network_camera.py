"""Latest-frame input from a PC relay; uploads arrive through an SSH tunnel."""
import threading
import time

import cv2
import numpy as np


class NetworkCamera:
    def __init__(self, camera):
        self.eye = camera.get('eye', 'left')
        if self.eye not in ('left', 'right'):
            raise ValueError('camera.eye must be left or right')
        self.condition = threading.Condition()
        self.sequence = self.consumed = 0
        self.received = 0.0
        self.frame = self.jpeg = None
        self.closed = False
        self.size = None

    def submit(self, jpeg):
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Invalid JPEG')
        height, width = frame.shape[:2]
        if width % 2 or width < 2 or height < 2 or width / height < 3:
            raise ValueError('Expected a side-by-side stereo JPEG')
        half = width // 2
        eye_frame = frame[:, :half] if self.eye == 'left' else frame[:, half:]
        with self.condition:
            self.jpeg = jpeg
            self.frame = eye_frame.copy()
            self.size = [width, height]
            self.sequence += 1
            self.received = time.monotonic()
            self.condition.notify_all()

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.sequence != self.consumed, timeout=1)
            if self.closed or self.sequence == self.consumed or time.monotonic() - self.received > 2:
                return False, None
            self.consumed = self.sequence
            return True, self.frame.copy()

    def info(self):
        with self.condition:
            return {'type': 'robot_stereo', 'camera': 'UDP_Camera', 'eye': self.eye,
                    'stereo_size': self.size, 'received_frames': self.sequence,
                    'age_seconds': round(time.monotonic()-self.received, 3) if self.received else None}

    def stereo_jpeg(self):
        with self.condition:
            return self.jpeg if self.received and time.monotonic()-self.received <= 2 else None

    def release(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
