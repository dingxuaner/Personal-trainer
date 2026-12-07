"""Decode the newest combined stereo frame, then select one eye for pose inference."""
import cv2
import numpy as np

from mjpeg_transport import LatestJpegStream


def select_eye(frame, layout, eye):
    if layout == 'mono':
        return frame
    if layout != 'side_by_side' or eye not in ('left', 'right'):
        raise ValueError('Unsupported camera layout or eye')
    height, width = frame.shape[:2]
    if width % 2 or width < 2 or height < 1:
        raise ValueError('Invalid combined stereo dimensions')
    midpoint = width // 2
    return frame[:, :midpoint].copy() if eye == 'left' else frame[:, midpoint:].copy()


class NetworkCamera:
    def __init__(self, config):
        self.config = config
        self.stream = LatestJpegStream(config['url'],
                                       stale_seconds=config.get('stale_seconds', 1.5),
                                       timeout=config.get('timeout_seconds', 4)).start()
        self.sequence = -1
        self.generation = None
        self.discontinuity = False
        self.dimensions = None
        self.error = None

    def read(self):
        packet = self.stream.next_frame(self.sequence, timeout=.75)
        if packet is None:
            self.error = self.stream.status()['error'] or 'Waiting for a new robot frame'
            return False, None
        self.sequence = packet.sequence
        generation = (packet.generation, packet.headers.get('x-source-generation'))
        if self.generation is not None and generation != self.generation:
            self.discontinuity = True
        self.generation = generation
        try:
            if int(packet.headers.get('x-relay-age-ms', '0')) > 1500:
                raise ValueError('Relay frame is stale')
            image = cv2.imdecode(np.frombuffer(packet.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Cannot decode robot JPEG')
            self.dimensions = [image.shape[1], image.shape[0]]
            selected = select_eye(image, self.config.get('layout', 'side_by_side'),
                                  self.config.get('eye', 'left'))
            self.error = None
            return True, selected
        except (ValueError, cv2.error) as exc:
            self.error = str(exc)
            return False, None

    def consume_discontinuity(self):
        changed = self.discontinuity
        self.discontinuity = False
        return changed

    def status(self):
        return {**self.stream.status(), 'camera': 'UDP_Camera',
                'layout': self.config.get('layout', 'side_by_side'),
                'eye': self.config.get('eye', 'left'),
                'stereo_dimensions': self.dimensions, 'decode_error': self.error}

    def release(self):
        self.stream.close()
