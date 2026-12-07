"""One RGB camera / one S100 BPU model / automatic three-exercise coaching."""
import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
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

from fusion_analysis import FusionCoach, LABELS
from pose_backend import PoseBackend, EDGES
from network_camera import NetworkCamera

ROOT = Path(__file__).resolve().parent


class CameraApp:
    def __init__(self, config):
        self.config = config
        self.engine = FusionCoach(config)
        self.condition = threading.Condition()
        self.commands = deque()
        self.stop = threading.Event()
        self.status = {'ready': False, 'error': None, 'feedback': '正在初始化模型和 RGB 摄像头'}
        self.jpeg = None
        self.sequence = 0
        self.updated = 0
        self.new_session()
        self.backend = PoseBackend(config['model'])
        camera = config['camera']
        if camera.get('source') == 'robot_stereo':
            self.cap = NetworkCamera(camera)
        else:
            self.cap = cv2.VideoCapture(camera['device'], cv2.CAP_V4L2)
            if not self.cap.isOpened():
                self.cap.release()
                raise RuntimeError('无法打开 RGB 摄像头，请检查 USB 和其他相机程序')
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera['width'])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera['height'])
            self.cap.set(cv2.CAP_PROP_FPS, camera['fps'])
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.thread = threading.Thread(target=self.run, name='rgb-pose-fusion', daemon=True)

    def new_session(self):
        self.session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
        folder = ROOT/'data'
        folder.mkdir(exist_ok=True)
        self.records_path = folder/(self.session+'.jsonl')
        self.records_path.touch()
        (folder/(self.session+'.json')).write_text(json.dumps({'config':self.config,'session_id':self.session},ensure_ascii=False,indent=2),encoding='utf-8')
        self.last_saved = None

    def run(self):
        times = deque(maxlen=45)
        failures = 0
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    failures += 1
                    self.engine.clear_cycles()
                    with self.condition:
                        self.status.update(ready=False, error='摄像头未返回画面，请检查连接')
                    if failures >= 10 and not isinstance(self.cap, NetworkCamera):
                        raise RuntimeError('摄像头连接中断')
                    self.stop.wait(.1)
                    continue
                failures = 0
                with self.condition:
                    commands = list(self.commands)
                    self.commands.clear()
                if 'reset' in commands:
                    self.engine.reset()
                    self.new_session()
                people, timing = self.backend.infer(frame)
                now = time.monotonic()
                winner, analysis = self.engine.update(people,frame.shape[1],frame.shape[0],now)
                if analysis['history']:
                    latest = analysis['history'][-1]
                    marker = (latest['exercise'],latest['number'])
                    if marker != self.last_saved:
                        with self.records_path.open('a',encoding='utf-8') as file:
                            file.write(json.dumps({**latest,'timestamp_utc':datetime.now(timezone.utc).isoformat()},ensure_ascii=False)+'\n')
                        self.last_saved = marker
                if winner is not None:
                    pts = np.asarray(winner['keypoints'])
                    xy = np.rint(pts[:,:2]).astype(int)
                    visible = pts[:,2] >= self.config['selection']['keypoint_confidence']
                    color = (70,220,100)
                    for a,b in EDGES:
                        if visible[a] and visible[b]:
                            cv2.line(frame,tuple(xy[a]),tuple(xy[b]),color,3,cv2.LINE_AA)
                    for point, show in zip(xy,visible):
                        if show:
                            cv2.circle(frame,tuple(point),4,(0,240,255),-1,cv2.LINE_AA)
                    x1,y1,x2,y2 = map(int,winner['bbox'])
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    cv2.putText(frame,f'TOP CONFIDENCE {winner["score"]:.2f}',(max(0,x1),max(90,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2,cv2.LINE_AA)
                times.append(now)
                fps = (len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 0.
                counts = analysis['counts']
                cv2.rectangle(frame,(0,0),(frame.shape[1],65),(22,31,40),-1)
                cv2.putText(frame,f'S100 {self.config["camera"].get("source", "RGB")} | {fps:.1f} FPS | {analysis["exercise"]}',(15,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(110,245,190),2,cv2.LINE_AA)
                cv2.putText(frame,f'Squat {counts["squat"]["total"]} | Pushup {counts["pushup"]["total"]} | Shoulder press {counts["shoulder_press"]["total"]}',(15,52),cv2.FONT_HERSHEY_SIMPLEX,.6,(235,235,235),1,cv2.LINE_AA)
                ok,encoded = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,self.config['camera']['jpeg_quality']])
                if not ok:
                    raise RuntimeError('JPEG 编码失败')
                with self.condition:
                    self.jpeg = encoded.tobytes()
                    self.sequence += 1
                    self.updated = time.monotonic()
                    self.status = {**analysis,'ready':True,'error':None,'fps':round(fps,1),
                                   'width':frame.shape[1],'height':frame.shape[0],
                                   'timing':{k:round(v,2) for k,v in timing.items()},'session_id':self.session}
                    self.condition.notify_all()
        except Exception as exc:
            traceback.print_exc()
            with self.condition:
                self.status.update(ready=False,error=str(exc))
                self.stop.set()
                self.condition.notify_all()
        finally:
            self.cap.release()


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self,*args):
            pass

        def body(self,data,mime,code=200):
            self.send_response(code)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path == '/api/input-frame':
                if self.client_address[0] not in ('127.0.0.1', '::1'):
                    self.close_connection = True
                    return self.body(b'Use the SSH tunnel', 'text/plain', 403)
                if not isinstance(app.cap, NetworkCamera):
                    self.close_connection = True
                    return self.body(b'Network input is disabled', 'text/plain', 409)
                self.connection.settimeout(8)
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 4 <= length <= 8*1024*1024:
                        raise ValueError('Invalid frame size')
                    if self.headers.get('Content-Type', '').split(';')[0] != 'image/jpeg':
                        raise ValueError('Expected image/jpeg')
                    jpeg = self.rfile.read(length)
                    if len(jpeg) != length:
                        raise ValueError('Truncated frame')
                    app.cap.submit(jpeg)
                except (ValueError, TimeoutError) as exc:
                    self.close_connection = True
                    return self.body(str(exc).encode(), 'text/plain', 400)
                return self.body(b'{"ok":true}', 'application/json')
            if self.path!='/api/reset':
                return self.body(b'Not found','text/plain',404)
            with app.condition:
                app.commands.append('reset')
            return self.body(b'{"ok":true}','application/json')

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path=='/':
                    return self.body((ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
                if path=='/api/status':
                    with app.condition:
                        status = dict(app.status)
                        if isinstance(app.cap, NetworkCamera):
                            status['source'] = app.cap.info()
                        if status['ready'] and time.monotonic()-app.updated>5:
                            status.update(ready=False,error='画面更新超时')
                    return self.body(json.dumps(status,ensure_ascii=False).encode(),'application/json; charset=utf-8')
                if path=='/api/config':
                    return self.body(json.dumps(app.config,ensure_ascii=False).encode(),'application/json; charset=utf-8')
                if path in ('/validation','/validation/report'):
                    report=ROOT/'validation/REPORT.html'
                    return self.body(report.read_bytes() if report.exists() else b'Report not generated yet',
                                     'text/html; charset=utf-8',200 if report.exists() else 503)
                if path=='/api/validation':
                    report=ROOT/'validation/report_summary.json'
                    return self.body(report.read_bytes() if report.exists() else b'{}',
                                     'application/json; charset=utf-8',200 if report.exists() else 503)
                if path=='/api/report':
                    with app.condition:
                        status = dict(app.status)
                    return self.body(json.dumps({'session_id':app.session,'counts':status.get('counts',{}),
                                     'recent_actions':status.get('history',[])},ensure_ascii=False,indent=2).encode(),'application/json; charset=utf-8')
                if path=='/input/stereo.jpg':
                    jpeg = app.cap.stereo_jpeg() if isinstance(app.cap, NetworkCamera) else None
                    return self.body(jpeg or b'Waiting for stereo input',
                                     'image/jpeg' if jpeg else 'text/plain', 200 if jpeg else 503)
                if path=='/frame.jpg':
                    with app.condition:
                        jpeg = app.jpeg if app.status['ready'] else None
                    return self.body(jpeg or b'Waiting for camera','image/jpeg' if jpeg else 'text/plain',200 if jpeg else 503)
                if path!='/stream.mjpg':
                    return self.body(b'Not found','text/plain',404)
                self.connection.settimeout(10)
                self.send_response(200)
                self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                sequence = -1
                while not app.stop.is_set():
                    with app.condition:
                        app.condition.wait_for(lambda:app.sequence!=sequence or app.stop.is_set(),timeout=5)
                        if app.stop.is_set():
                            break
                        if app.jpeg is None or app.sequence==sequence:
                            continue
                        sequence,jpeg=app.sequence,app.jpeg
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                    self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError,TimeoutError):
                pass
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(ROOT/'config.json'))
    parser.add_argument('--device')
    parser.add_argument('--port',type=int)
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.device:config['camera']['device']=args.device
    if args.port:config['server']['port']=args.port
    # The lock is held for the whole process; a second launch cannot open camera.
    with (ROOT/'.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('融合程序已在运行，请打开预览网页，或先停止原进程')
        app=CameraApp(config)
        try:
            server=ThreadingHTTPServer((config['server']['host'],config['server']['port']),handler_for(app))
        except Exception:
            app.cap.release()
            raise
        app.thread.start()
        def shutdown(*_):
            app.stop.set()
            if isinstance(app.cap, NetworkCamera): app.cap.release()
            with app.condition:app.condition.notify_all()
            threading.Thread(target=server.shutdown,daemon=True).start()
        signal.signal(signal.SIGINT,shutdown)
        signal.signal(signal.SIGTERM,shutdown)
        print(f'Fitness fusion ready: http://<S100-IP>:{config["server"]["port"]}',flush=True)
        print('Auto: squat / pushup / shoulder_press. Only highest-confidence person is used.',flush=True)
        try:server.serve_forever(poll_interval=.2)
        finally:
            app.stop.set()
            server.server_close()
            app.thread.join(timeout=3)


if __name__=='__main__':main()
