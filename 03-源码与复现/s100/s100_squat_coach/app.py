"""Run S100 side-view squat coaching with a headless browser preview."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading
import time
import traceback
from urllib.parse import urlsplit

import cv2

from pose_backend import PoseBackend, draw_people
from squat_analysis import SquatAnalyzer
from target_tracking import TargetSelector

ROOT = Path(__file__).resolve().parent


class Pipeline:
    def __init__(self, args, config):
        self.config = config
        self.analyzer = SquatAnalyzer(config)
        self.selector = TargetSelector(config)
        self.lock = threading.Condition()
        self.stop = threading.Event()
        self.reset_requested = threading.Event()
        self.reselect_requested = threading.Event()
        self.jpeg = None
        self.sequence = 0
        self.updated = 0
        self.status = {'ready': False, 'error': None, 'feedback': '正在初始化模型和摄像头',
                       'total': 0, 'passed': 0, 'adjust': 0}
        self.backend = PoseBackend()
        self.cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError('Cannot open '+args.device+'; check connection and other camera programs')
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        times = deque(maxlen=45)
        failures = 0
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    failures += 1
                    if failures >= 10:
                        raise RuntimeError('摄像头未返回画面，请检查 USB 连接')
                    time.sleep(.1)
                    continue
                failures = 0
                if self.reset_requested.is_set():
                    self.analyzer.reset()
                    self.reset_requested.clear()
                if self.reselect_requested.is_set():
                    self.selector.reset()
                    self.analyzer.reset_tracking()
                    self.reselect_requested.clear()
                start = time.monotonic()
                people = self.backend.infer(frame)
                infer_ms = (time.monotonic()-start)*1000
                now = time.monotonic()
                image_size = (frame.shape[1], frame.shape[0])
                target, tracking = self.selector.update(people, image_size, now)
                analysis = self.analyzer.update([target] if target is not None else [], image_size, now)
                if target is None:
                    analysis['feedback'] = tracking['target_feedback']
                times.append(now)
                fps = (len(times)-1)/(times[-1]-times[0]) if len(times) > 1 else 0
                if target is not None:
                    draw_people(frame, [target], self.config['keypoint_confidence'])
                    x1, y1, x2, y2 = map(int, target['box'])
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (80,220,80), 2)
                    cv2.putText(frame, f'TRAINER {target["score"]:.2f}', (max(0,x1),max(95,y1-8)),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, (80,220,80), 2, cv2.LINE_AA)
                # Chinese feedback is rendered by the browser; OpenCV draws numeric labels.
                text = f'S100 SQUAT | {fps:.1f} FPS | Total {analysis["total"]} | Pass {analysis["passed"]} | Adjust {analysis["adjust"]}'
                cv2.rectangle(frame, (0,0), (frame.shape[1],75), (25,35,40), -1)
                cv2.putText(frame, text, (15,28), cv2.FONT_HERSHEY_SIMPLEX, .65, (100,240,180), 2, cv2.LINE_AA)
                if analysis['knee_angle'] is not None:
                    cv2.putText(frame, f'Knee {analysis["knee_angle"]:.1f} deg | Torso lean {analysis["torso_lean"]:.1f} deg | {analysis["phase"]}',
                                (15,58), cv2.FONT_HERSHEY_SIMPLEX, .6, (235,235,235), 1, cv2.LINE_AA)
                ok, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY,80])
                if not ok:
                    raise RuntimeError('JPEG encoding failed')
                status = {**analysis, **tracking, 'ready': True, 'error': None, 'fps': round(fps,1),
                          'width': frame.shape[1], 'height': frame.shape[0],
                          'people': len(people), 'pose_pipeline_ms': round(infer_ms,2)}
                with self.lock:
                    self.jpeg = data.tobytes()
                    self.sequence += 1
                    self.updated = time.monotonic()
                    self.status = status
                    self.lock.notify_all()
        except Exception as exc:
            traceback.print_exc()
            with self.lock:
                self.status.update(ready=False, error=str(exc))
                self.stop.set()
                self.lock.notify_all()
        finally:
            self.cap.release()


def make_handler(pipeline):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def body(self, data, mime, code=200):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path == '/':
                    return self.body((ROOT/'index.html').read_bytes(), 'text/html; charset=utf-8')
                if path == '/api/status':
                    with pipeline.lock:
                        status = dict(pipeline.status)
                        if status['ready'] and time.monotonic()-pipeline.updated > 5:
                            status.update(ready=False, error='摄像头画面更新超时')
                    return self.body(json.dumps(status, ensure_ascii=False).encode(), 'application/json; charset=utf-8')
                if path == '/api/config':
                    return self.body(json.dumps(pipeline.config).encode(), 'application/json')
                if path == '/frame.jpg':
                    with pipeline.lock:
                        jpeg = pipeline.jpeg if pipeline.status['ready'] else None
                    return self.body(jpeg or b'Waiting for camera', 'image/jpeg' if jpeg else 'text/plain', 200 if jpeg else 503)
                if path != '/stream.mjpg':
                    return self.body(b'Not found', 'text/plain', 404)
                self.connection.settimeout(10)
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                sequence = -1
                while not pipeline.stop.is_set():
                    with pipeline.lock:
                        pipeline.lock.wait_for(lambda: pipeline.sequence != sequence or pipeline.stop.is_set(), timeout=5)
                        if pipeline.stop.is_set():
                            break
                        if pipeline.jpeg is None or pipeline.sequence == sequence:
                            continue
                        sequence, jpeg = pipeline.sequence, pipeline.jpeg
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def do_POST(self):
            if self.path == '/api/reselect':
                pipeline.reselect_requested.set()
                return self.body(b'{"ok":true}', 'application/json')
            if self.path != '/api/reset':
                return self.body(b'Not found', 'text/plain', 404)
            pipeline.reset_requested.set()
            self.body(b'{"ok":true}', 'application/json')
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='/dev/video0')
    parser.add_argument('--port', type=int, default=8081)
    parser.add_argument('--config', default=str(ROOT/'config.json'))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    pipeline = Pipeline(args, config)
    try:
        server = ThreadingHTTPServer(('0.0.0.0', args.port), make_handler(pipeline))
    except Exception:
        pipeline.cap.release()
        raise
    pipeline.thread.start()
    def shutdown(*_):
        pipeline.stop.set()
        with pipeline.lock:
            pipeline.lock.notify_all()
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    print(f'Squat coach ready: http://<S100-IP>:{args.port}', flush=True)
    print('Keep the trainer fully visible; confidence filtering and single-target tracking enabled.', flush=True)
    try:
        server.serve_forever(poll_interval=.2)
    finally:
        pipeline.stop.set()
        server.server_close()
        pipeline.thread.join(timeout=3)


if __name__ == '__main__':
    main()
