"""S100 shoulder coach: board-side BPU inference, camera, rules and web preview."""
import argparse
from collections import deque
import csv
from datetime import datetime, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading
import time
import traceback
from urllib.parse import urlsplit
from uuid import uuid4

import cv2
import numpy as np

from pose_backend import PoseBackend, EDGES
from shoulder_analysis import Settings, ShoulderAnalyzer, select_primary_person

ROOT = Path(__file__).resolve().parent
FIELDS = ["session_id", "timestamp_utc", "rep", "duration_s", "up_s", "down_s",
          "left_rom_deg", "right_rom_deg", "max_difference_deg", "within_demo_rules",
          "issue_codes", "feedback"]


class Coach:
    def __init__(self, config):
        self.config = config
        self.condition = threading.Condition(threading.RLock())
        self.stop = threading.Event()
        self.analyzer = ShoulderAnalyzer(Settings(**config["analysis"]))
        self.jpeg = None
        self.sequence = 0
        self.updated = 0
        self.status = {"ready": False, "error": None, "fps": 0, "people": 0,
                       "width": 0, "height": 0, "timing": {}}
        self.data_dir = ROOT / "data"
        self.data_dir.mkdir(exist_ok=True)
        self.backend = PoseBackend(config["model"])
        camera = config["camera"]
        self.cap = cv2.VideoCapture(camera["device"], cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("无法打开摄像头 " + camera["device"] + "，请检查是否被其他程序占用")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera["height"])
        self.cap.set(cv2.CAP_PROP_FPS, camera["fps"])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.new_session()
        self.thread = threading.Thread(target=self.run, name="camera-inference", daemon=True)
        self.thread.start()

    def new_session(self):
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
        self.csv_path = self.data_dir / (self.session_id+".csv")
        self.analyzer.reset()
        self.logged = 0
        # Keep the settings alongside each session so thresholds are traceable.
        (self.data_dir / (self.session_id+".json")).write_text(
            json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
                        "config": self.config, "keypoint_format": "COCO-17",
                        "coordinate_space": "original_image_pixels"}, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as file:
            csv.DictWriter(file, fieldnames=FIELDS).writeheader()

    def record(self):
        for rep in self.analyzer.reps[self.logged:]:
            row = {**rep, "session_id": self.session_id,
                   "timestamp_utc": datetime.now(timezone.utc).isoformat()}
            row["issue_codes"] = ";".join(row["issue_codes"])
            row["feedback"] = "；".join(row["feedback"])
            with self.csv_path.open("a", encoding="utf-8", newline="") as file:
                csv.DictWriter(file, fieldnames=FIELDS).writerow(row)
            self.logged += 1

    def get_status(self):
        with self.condition:
            status = dict(self.status)
            age = time.monotonic()-self.updated if self.updated else None
            if status["ready"] and age > 4:
                status.update(ready=False, error="摄像头画面已超时")
            analysis = self.analyzer.snapshot(status.pop("signal", "no_person"))
            return {**status, "application": "s100_shoulder_coach", "frame_age_s": round(age, 2) if age is not None else None,
                    "session_id": self.session_id, "analysis": analysis,
                    "rules": self.config["analysis"], "view": "front_2d"}

    def action(self, action):
        with self.condition:
            if action == "reset":
                self.new_session()
            elif action in ("start", "pause"):
                if action == "start" and (not self.status["ready"] or time.monotonic()-self.updated > 4):
                    raise ValueError("摄像头尚未准备好")
                self.analyzer.set_active(action == "start")
            else:
                raise ValueError("Unknown action")

    def run(self):
        times = deque(maxlen=45)
        failures = 0
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    failures += 1
                    # Immediately block stale analysis; do not bridge capture loss.
                    with self.condition:
                        self.status.update(ready=False, error="摄像头暂时没有返回画面")
                        self.analyzer.update([], time.monotonic())
                        self.status["signal"] = "no_person"
                    if failures >= 10:
                        raise RuntimeError("摄像头停止返回画面，请检查 USB 连接")
                    self.stop.wait(.1)
                    continue
                failures = 0
                people, timing = self.backend.infer(frame)
                now = time.monotonic()
                times.append(now)
                fps = (len(times)-1)/(times[-1]-times[0]) if len(times) > 1 else 0
                with self.condition:
                    analysis = self.analyzer.update(people, now)
                    self.record()
                target = select_primary_person(people)
                for person in ([target] if target is not None else []):
                    points = np.asarray(person["keypoints"])
                    visible = points[:, 2] >= self.config["analysis"]["keypoint_confidence"]
                    xy = np.rint(points[:, :2]).astype(int)
                    color = (50, 210, 100)
                    if analysis["warnings"]: color = (30, 120, 255)
                    x1, y1, x2, y2 = np.rint(person["bbox"]).astype(int)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f'Target {person["score"]:.0%}', (max(0, x1), max(60, y1-8)),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
                    for a, b in EDGES:
                        if visible[a] and visible[b]:
                            cv2.line(frame, tuple(xy[a]), tuple(xy[b]), color, 3, cv2.LINE_AA)
                    for pt, show in zip(xy, visible):
                        if show: cv2.circle(frame, tuple(pt), 4, (0, 240, 255), -1, cv2.LINE_AA)
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), (23, 25, 32), -1)
                cv2.putText(frame, f'Shoulder press | Reps {analysis["count"]} | {analysis["phase"]} | {fps:.1f} FPS',
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (225, 235, 245), 1, cv2.LINE_AA)
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.config["camera"]["jpeg_quality"]])
                if not ok: raise RuntimeError("JPEG 编码失败")
                with self.condition:
                    self.jpeg = encoded.tobytes()
                    self.sequence += 1
                    self.updated = time.monotonic()
                    self.status = {"ready": True, "error": None, "fps": round(fps, 1),
                                   "people": len(people), "width": frame.shape[1], "height": frame.shape[0],
                                   "tracked_people": int(target is not None),
                                   "target_score": target["score"] if target is not None else None,
                                   "target_bbox": target["bbox"] if target is not None else None,
                                   "target_selection": "highest_detection_confidence",
                                   "signal": analysis["signal"], "timing": {k: round(v, 2) for k, v in timing.items()}}
                    self.condition.notify_all()
        except Exception as exc:
            traceback.print_exc()
            with self.condition:
                self.analyzer.set_active(False)
                self.status.update(ready=False, error=str(exc))
                self.stop.set()
                self.condition.notify_all()
        finally:
            self.cap.release()

    def close(self):
        self.stop.set()
        with self.condition: self.condition.notify_all()
        self.thread.join(timeout=5)


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, coach, **kwargs):
        self.coach = coach
        super().__init__(*args, **kwargs)

    def log_message(self, *_):
        pass

    def send_body(self, body, mime="application/json; charset=utf-8", code=200, attachment=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if attachment: self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.end_headers()
        self.wfile.write(body)

    def json_body(self, value, code=200):
        self.send_body(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"), code=code)

    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path == "/":
                return self.send_body((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path in ("/api/status", "/status", "/health"):
                status = self.coach.get_status()
                return self.json_body(status, 503 if path == "/health" and not status["ready"] else 200)
            if path == "/api/export":
                with self.coach.condition:
                    return self.send_body(self.coach.csv_path.read_bytes(), "text/csv; charset=utf-8",
                                          attachment=self.coach.csv_path.name)
            if path == "/frame.jpg":
                with self.coach.condition:
                    jpeg = self.coach.jpeg if self.coach.get_status()["ready"] else None
                return self.send_body(jpeg or b"Camera not ready", "image/jpeg" if jpeg else "text/plain", 200 if jpeg else 503)
            if path != "/stream.mjpg":
                return self.json_body({"error": "Not found"}, 404)
            self.connection.settimeout(8)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sequence = -1
            while not self.coach.stop.is_set():
                with self.coach.condition:
                    self.coach.condition.wait_for(lambda: self.coach.sequence != sequence or self.coach.stop.is_set(), timeout=3)
                    if self.coach.stop.is_set(): break
                    if self.coach.jpeg is None or self.coach.sequence == sequence: continue
                    sequence, jpeg = self.coach.sequence, self.coach.jpeg
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "+str(len(jpeg)).encode()+b"\r\n\r\n"+jpeg+b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/session/start", "/api/session/pause", "/api/session/reset"):
            return self.json_body({"error": "Not found"}, 404)
        # Mutations are same-origin only; no permissive CORS headers.
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.json_body({"error": "Origin mismatch"}, 403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 1024:
                self.close_connection = True
                return self.json_body({"error": "Request body too large"}, 413)
            if length: self.rfile.read(length)
            self.coach.action(path.rsplit("/", 1)[-1])
            return self.json_body(self.coach.get_status())
        except ValueError as exc:
            return self.json_body({"error": str(exc)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--port", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.port is not None: config["server"]["port"] = args.port
    if args.device: config["camera"]["device"] = args.device
    coach = Coach(config)
    server = None
    try:
        server = ThreadingHTTPServer((config["server"]["host"], config["server"]["port"]), partial(Handler, coach=coach))
        server.daemon_threads = True
        def stop(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        print(f'Shoulder coach listening on port {config["server"]["port"]}', flush=True)
        server.serve_forever(poll_interval=.2)
    finally:
        if server: server.server_close()
        coach.close()


if __name__ == "__main__":
    main()
