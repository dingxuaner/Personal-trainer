"""S100 YOLO11 Pose push-up coach for a USB camera or a local video."""

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import threading
import time
import traceback
from urllib.parse import urlsplit

import cv2

from pose_backend import PoseBackend, draw_people
from pushup_analysis import PushupAnalyzer, Rules

ROOT = Path(__file__).resolve().parent


class Pipeline:
    def __init__(self, args, rules):
        self.video = args.video
        self.device = args.device
        self.rules = rules
        self.analyzer = PushupAnalyzer(rules)
        self.backend = PoseBackend()
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.jpeg = None
        self.sequence = 0
        self.updated = 0
        self.status = {
            **self.analyzer.status("正在等待画面"),
            "ready": False, "ended": False, "error": None, "fps": 0, "people": 0,
        }
        self.thread = threading.Thread(target=self.run, daemon=True)

    def open_source(self):
        if self.video:
            cap = cv2.VideoCapture(str(self.video))
        else:
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            if self.video:
                raise RuntimeError(f"无法打开视频 {self.video}")
            raise RuntimeError(f"无法打开 {self.device}，请检查连接或停止占用摄像头的程序")
        return cap

    def reset(self):
        with self.condition:
            self.analyzer.reset()
            self.status.update(self.analyzer.status("请伸直手臂，保持上撑姿势"))

    def run(self):
        cap = None
        try:
            cap = self.open_source()
            self.process(cap)
        except Exception as exc:
            traceback.print_exc()
            with self.condition:
                self.status.update(ready=False, error=str(exc))
                self.condition.notify_all()
        finally:
            if cap is not None:
                cap.release()

    def process(self, cap):
        failures = 0
        times = deque(maxlen=45)
        video_fps = cap.get(cv2.CAP_PROP_FPS) if self.video else 0
        if self.video and (not math.isfinite(video_fps) or video_fps <= 0):
            video_fps = 30
        replay_started_at = time.monotonic()
        while not self.stopped.is_set():
            if self.video and self.stopped.wait(
                max(0, replay_started_at + self.sequence / video_fps - time.monotonic())
            ):
                return
            ok, frame = cap.read()
            captured_at = time.monotonic()
            if not ok:
                if self.video:
                    if self.sequence == 0:
                        raise RuntimeError("视频没有可解码的画面")
                    with self.condition:
                        self.status.update(ended=True)
                        self.condition.notify_all()
                    return
                failures += 1
                if failures >= 10:
                    raise RuntimeError("摄像头未返回画面，请检查 USB 连接和设备占用")
                self.stopped.wait(0.10)
                continue

            failures = 0
            people = self.backend.infer(frame)
            finished = time.monotonic()
            times.append(finished)
            fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
            height, width = frame.shape[:2]
            draw_people(frame, people, self.rules.confidence)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError("JPEG 编码失败")
            with self.condition:
                timestamp = self.sequence / video_fps if self.video else captured_at
                analysis = self.analyzer.update(people, width, height, timestamp)
                self.jpeg = jpeg.tobytes()
                self.sequence += 1
                self.updated = time.monotonic()
                self.status = {
                    **analysis,
                    "ready": True, "ended": False, "error": None, "fps": round(fps, 1),
                    "width": width, "height": height, "people": len(people),
                    "pose_pipeline_ms": round((finished - captured_at) * 1000, 1),
                }
                self.condition.notify_all()


def handler_for(pipeline):
    page = (ROOT / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_body(self, data, mime, code=200):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, payload):
            self.send_body(json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path == "/":
                    return self.send_body(page, "text/html; charset=utf-8")
                if path == "/api/status":
                    with pipeline.condition:
                        status = pipeline.status.copy()
                        if status["ready"] and not status["ended"] and time.monotonic() - pipeline.updated > 5:
                            status.update(ready=False, error="画面更新超时")
                    return self.send_json(status)
                if path == "/frame.jpg":
                    with pipeline.condition:
                        jpeg = pipeline.jpeg if pipeline.status["ready"] else None
                    if jpeg:
                        return self.send_body(jpeg, "image/jpeg")
                    return self.send_body(b"No frame available", "text/plain", 503)
                if path == "/stream.mjpg":
                    return self.stream()
                return self.send_body(b"Not found", "text/plain", 404)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def do_POST(self):
            try:
                if urlsplit(self.path).path == "/api/reset":
                    pipeline.reset()
                    return self.send_json({"ok": True})
                return self.send_body(b"Not found", "text/plain", 404)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def stream(self):
            self.connection.settimeout(10)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sequence = 0
            while not pipeline.stopped.is_set():
                with pipeline.condition:
                    pipeline.condition.wait_for(
                        lambda: pipeline.sequence != sequence or pipeline.status["error"]
                        or pipeline.status["ended"] or pipeline.stopped.is_set(),
                        timeout=5,
                    )
                    if pipeline.status["error"] or pipeline.stopped.is_set():
                        break
                    if pipeline.sequence == sequence:
                        if pipeline.status["ended"]:
                            break
                        continue
                    sequence, jpeg = pipeline.sequence, pipeline.jpeg
                header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                self.wfile.write(header.encode() + jpeg + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"--frame--\r\n")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--device", default="/dev/video0", help="USB camera device (default /dev/video0)")
    source.add_argument("--video", type=Path, help="play a local video file once")
    parser.add_argument("--bind", default="0.0.0.0", help="address for the browser preview")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    if args.video and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    try:
        rules = Rules(**json.loads(args.config.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(f"Invalid rules: {exc}")

    pipeline = Pipeline(args, rules)
    with ThreadingHTTPServer((args.bind, args.port), handler_for(pipeline)) as server:
        def shutdown(*_):
            pipeline.stopped.set()
            with pipeline.condition:
                pipeline.condition.notify_all()
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, shutdown)
        signal.signal(signal.SIGTERM, shutdown)
        pipeline.thread.start()
        print(f"Push-up coach: http://{args.bind}:{server.server_port}", flush=True)
        try:
            server.serve_forever(poll_interval=0.2)
        finally:
            pipeline.stopped.set()
            with pipeline.condition:
                pipeline.condition.notify_all()
            pipeline.thread.join(timeout=5)


if __name__ == "__main__":
    main()
