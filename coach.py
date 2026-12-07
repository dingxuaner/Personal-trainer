"""Single-device fitness memory service. Start with python coach.py."""
import threading
import re
import time
import base64
import hashlib
import json
import math
from pathlib import Path
import secrets
import sqlite3
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DB = ROOT / "fitness.sqlite3"
MODELS = {
    "face_detection_yunet": "face_detection_yunet_2023mar.onnx",
    "face_recognition_sface": "face_recognition_sface_2021dec.onnx",
}


def setup_models():
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    for group, name in MODELS.items():
        path = folder / name
        relative = "opencv/opencv_zoo/main/models/" + group + "/" + name
        with urlopen("https://raw.githubusercontent.com/" + relative, timeout=120) as response:
            pointer = response.read()
        if pointer.startswith(b"version https://git-lfs.github.com/spec/"):
            digest = next(line.split(":")[1] for line in pointer.decode().splitlines() if line.startswith("oid sha256:"))
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                continue
            with urlopen("https://media.githubusercontent.com/media/" + relative, timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("模型校验失败")
        else:
            data = pointer
        temp = path.with_suffix(".part")
        temp.write_bytes(data)
        temp.replace(path)


def pick_engine():
    if "--lbph" in sys.argv:
        return "lbph"
    if "--sface" in sys.argv:
        return "sface"
    # 模型已下载时默认使用更稳定的 YuNet + SFace
    return "sface" if all((ROOT / "models" / n).is_file() for n in MODELS.values()) else "lbph"


ENGINE = pick_engine()


def lbph(cv2, np, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, 1.1, 6, minSize=(64, 64))
    if len(faces) != 1:
        raise FrameUnavailable("请让一人正面入镜，再试一次")
    x, y, w, h = faces[0]
    face = cv2.resize(gray[y:y+h, x:x+w], (98, 98), interpolation=cv2.INTER_AREA)
    face = cv2.GaussianBlur(face, (3,3), 0)
    center = face[1:-1,1:-1]
    codes = np.zeros_like(center)
    for i,(dy,dx) in enumerate(((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))):
        codes |= ((face[dy:dy+96, dx:dx+96] >= center).astype(np.uint8) << i)
    hist = []
    for row in range(0,96,16):
        for col in range(0,96,16):
            counts = np.bincount(codes[row:row+16,col:col+16].ravel(), minlength=256)
            hist.extend(np.sqrt(counts / (256 * 36)))
    return hist


def ascii_safe(path):
    # OpenCV DNN 在 Windows 上无法读取含中文等非 ASCII 字符的模型路径。
    try:
        str(path).encode("ascii")
        return path
    except UnicodeEncodeError:
        cache = Path.home() / ".ddc-coach-models"
        cache.mkdir(exist_ok=True)
        target = cache / path.name
        if not target.exists() or target.stat().st_size != path.stat().st_size:
            target.write_bytes(path.read_bytes())
        return target


def embedding(data):
    try:
        import cv2
        import numpy as np
    except ImportError:
        raise ValueError("请先安装 requirements.txt 中的人脸识别依赖")
    paths = [ascii_safe(ROOT / "models" / n) for n in MODELS.values()]
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法读取摄像头画面")
    if ENGINE == "lbph":
        return lbph(cv2,np,image)
    if not all(p.is_file() for p in paths):
        raise ValueError("请先运行 python coach.py --models 下载人脸模型")
    h, w = image.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(paths[0]), "", (w, h), 0.85)
    _, faces = detector.detect(image)
    if faces is None or len(faces) != 1:
        raise FrameUnavailable("请让一人正面入镜，再试一次")
    recognizer = cv2.FaceRecognizerSF.create(str(paths[1]), "")
    feature = recognizer.feature(recognizer.alignCrop(image, faces[0])).ravel()
    return (feature / np.linalg.norm(feature)).tolist()


def init():
    with sqlite3.connect(DB) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS people(id TEXT PRIMARY KEY,name TEXT,vector TEXT);
        CREATE TABLE IF NOT EXISTS profiles(person TEXT PRIMARY KEY REFERENCES people ON DELETE CASCADE,
            height REAL, weight REAL, goal TEXT DEFAULT '', photo TEXT, revision INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS logins(token TEXT PRIMARY KEY,person TEXT REFERENCES people ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS visits(person TEXT REFERENCES people ON DELETE CASCADE, at INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS workouts(person TEXT REFERENCES people ON DELETE CASCADE,id TEXT,body TEXT,
            PRIMARY KEY(person,id));
        CREATE TABLE IF NOT EXISTS pose_inbox(token TEXT PRIMARY KEY REFERENCES logins ON DELETE CASCADE,
            revision TEXT NOT NULL, body TEXT NOT NULL);
        """)


def identity(db, person, name):
    token = secrets.token_urlsafe(32)
    db.execute("INSERT INTO logins VALUES(?,?)", (token, person))
    at = time.time_ns() // 1_000_000
    db.execute("INSERT INTO visits VALUES(?,?)", (person, at))
    return dict(token=token, userId=person, displayName=name, records=history(db, person), visitAt=at)


def history(db, person):
    return [json.loads(row[0]) for row in db.execute(
        "SELECT body FROM workouts WHERE person=? ORDER BY rowid DESC", (person,))]


class FrameUnavailable(ValueError):
    pass


# Only transient camera continuity, including the current visitor's descriptor.
# One short-lived slot per open dashboard. Never persist visitor descriptors.
tracks = {}
track_lock = threading.Lock()


def observe(db, raw, camera, token=""):
    if not camera or len(camera) > 80:
        raise ValueError("缺少看板编号")
    vector = embedding(raw)
    now = time.monotonic()
    with track_lock:
        for key in list(tracks):
            if key != camera and now - tracks[key]["seen"] > 60:
                del tracks[key]
        scores = member_scores(db, vector)
        member = candidate(scores)
        old = tracks.setdefault(camera, {"seen": now})
        old["seen"] = now
        same_person = old.get("person") == member and (
            member is not None or resembles(old.get("vector"), vector)
        )
        if same_person and old.get("token") == token and db.execute(
            "SELECT 1 FROM logins WHERE token=?", (token,)
        ).fetchone():
            old.pop("pending", None)
            return {"same": True}
        pending = old.get("pending")
        if pending is None or pending[0] != member or (member is None and not resembles(pending[1], vector)):
            old["pending"] = (member, vector, 1)
            return {"pending": True}
        count = pending[2] + 1
        if member is None and count < 3:
            old["pending"] = (member, vector, count)
            return {"pending": True}
        result = dispatch(db, "/api/recognize", raw, token, "", feature=vector)
        db.commit()
        tracks[camera] = dict(vector=vector, seen=now, token=result["token"], person=member)
        return result


def thumbnail(raw):
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("照片格式无效")
    h,w = img.shape[:2]
    scale = min(1, 240/max(h,w))
    small = cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY,85])
    if not ok:
        raise ValueError("照片处理失败")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def profile_data(db, path, raw):
    if path == "/api/profiles":
        rows = db.execute("""SELECT p.id,p.name,p.vector IS NOT NULL,f.photo,
            (SELECT COUNT(*) FROM workouts w WHERE w.person=p.id),
            (SELECT MAX(at) FROM visits v WHERE v.person=p.id)
            FROM people p LEFT JOIN profiles f ON f.person=p.id
            ORDER BY (p.vector IS NOT NULL) DESC,6 DESC""")
        return [dict(zip(("id","name","member","photo","count","lastVisit"),r)) for r in rows]
    data = json.loads(raw)
    if path == "/api/profile/delete-many":
        ids = data.get("ids") if isinstance(data,dict) else None
        if not isinstance(ids,list) or not ids or any(not isinstance(pid,str) or not pid for pid in ids):
            raise ValueError("请至少选择一份档案")
        db.execute("BEGIN IMMEDIATE")
        db.executemany("DELETE FROM people WHERE id=?", ((pid,) for pid in set(ids)))
        return {}
    pid = data["id"]
    db.execute("BEGIN IMMEDIATE")
    person = db.execute("SELECT name FROM people WHERE id=?", (pid,)).fetchone()
    if not person:
        raise ValueError("档案已不存在，请刷新列表")
    if path == "/api/profile/delete":
        db.execute("DELETE FROM people WHERE id=?", (pid,))
        return {}
    if path == "/api/profile/face":
        photos = data.get("photos")
        if not isinstance(photos,list) or len(photos) != 3:
            raise ValueError("请拍摄三张单人照片")
        images = [base64.b64decode(photo, validate=True) for photo in photos]
        features = [embedding(image) for image in images]
        if not db.execute("SELECT vector IS NOT NULL FROM people WHERE id=?",(pid,)).fetchone()[0]:
            raise ValueError("仅会员可重新录入人脸")
        people = db.execute("SELECT vector FROM people WHERE id<>? AND vector IS NOT NULL",(pid,))
        if any(match_score(f,json.loads(v)) >= match_threshold() for (v,) in people for f in features):
            raise ValueError("画面疑似属于另一位会员，请重新拍摄")
        db.execute("UPDATE people SET vector=? WHERE id=?",
                   (json.dumps({"engine":ENGINE,"features":features[0],"extra":features[1:]}),pid))
        db.execute("INSERT INTO profiles(person,photo,revision) VALUES(?,?,1) ON CONFLICT(person) DO UPDATE SET photo=excluded.photo,revision=profiles.revision+1",
                   (pid,thumbnail(images[0])))
    db.execute("INSERT OR IGNORE INTO profiles(person) VALUES(?)",(pid,))
    if path == "/api/profile/save":
        name,goal = data.get("name"),data.get("goal","")
        if not isinstance(name,str) or not 1<=len(name.strip())<=32 or not isinstance(goal,str) or len(goal)>500:
            raise ValueError("姓名需为 1 至 32 字，目标最多 500 字")
        for key,maximum in (("height",300),("weight",700)):
            v = data.get(key)
            if v is not None and (type(v) not in (int,float) or not 0<v<=maximum):
                raise ValueError("身高或体重超出可填写范围")
        photo = data.get("newPhoto")
        if photo:
            photo = thumbnail(base64.b64decode(photo,validate=True))
        changed = db.execute("""UPDATE profiles SET height=?,weight=?,goal=?,photo=COALESCE(?,photo),
            revision=revision+1 WHERE person=? AND revision=?""",
            (data.get("height"),data.get("weight"),goal.strip(),photo,pid,data.get("revision")))
        if changed.rowcount != 1:
            raise ValueError("档案已在其他窗口修改，请重新打开后保存")
        db.execute("UPDATE people SET name=? WHERE id=?",(name.strip(),pid))
    row = db.execute("""SELECT p.id,p.name,f.height,f.weight,f.goal,f.photo,f.revision,p.vector IS NOT NULL FROM people p
        JOIN profiles f ON f.person=p.id WHERE p.id=?""",(pid,)).fetchone()
    return dict(zip(("id","name","height","weight","goal","photo","revision","member"),row),records=history(db,pid))


def match_threshold():
    return 0.87 if ENGINE == "lbph" else 0.45


def match_score(vector, template):
    if template["engine"] != ENGINE:
        return -1
    return max(sum(a*b for a,b in zip(vector, sample))
               for sample in [template["features"], *template.get("extra", [])])


def resembles(previous, current):
    threshold = 0.82 if ENGINE == "lbph" else match_threshold()
    return previous is not None and sum(a*b for a,b in zip(previous,current)) >= threshold


def member_scores(db, vector):
    people = db.execute("SELECT id,name,vector FROM people WHERE vector IS NOT NULL")
    templates = [(pid,name,json.loads(v)) for pid,name,v in people]
    if any(template["engine"] != ENGINE for _,_,template in templates):
        raise ValueError("已有会员使用另一种人脸模型，请切回原识别模式")
    return sorted(((match_score(vector,template),pid,name) for pid,name,template in templates),reverse=True)


def candidate(scores):
    if not scores or scores[0][0] < match_threshold():
        return None
    if len(scores) > 1 and scores[0][0]-scores[1][0]<0.05:
        raise ValueError("匹配结果接近，请调整光线后重试")
    return scores[0][1]


def dispatch(db, path, raw, token, name, feature=None):
    if path in ("/api/profiles", "/api/profile", "/api/profile/save", "/api/profile/delete", "/api/profile/delete-many", "/api/profile/face"):
        return profile_data(db,path,raw)
    if path in ("/api/recognize", "/api/register", "/api/guest"):
        register = path.endswith("register")
        vector = None if path.endswith("guest") else (feature if feature is not None else embedding(raw))
        db.execute("BEGIN IMMEDIATE")
        people = db.execute("SELECT id,name,vector FROM people WHERE vector IS NOT NULL").fetchall()
        if vector is not None:
            if any(json.loads(v)["engine"] != ENGINE for _,_,v in people):
                raise ValueError("已有会员使用另一种人脸模型，请切回原识别模式")
            scores = sorted(((match_score(vector,json.loads(v)), p,n)
                             for p,n,v in people), reverse=True)
            if scores and scores[0][0] >= match_threshold():
                if register:
                    raise ValueError("此人脸已注册，请使用识别")
                if len(scores)==1 or scores[0][0]-scores[1][0]>=0.05:
                    if feature is not None and token and db.execute(
                        "SELECT 1 FROM logins WHERE token=? AND person=?", (token,scores[0][1])
                    ).fetchone():
                        return dispatch(db,"/api/current",b"",token,"")
                    return identity(db, *scores[0][1:])
                raise ValueError("匹配结果接近，请调整光线后重试")
        if register and not 1<=len(name.strip())<=32:
            raise ValueError("昵称需为 1 至 32 个字符")
        person = ("member-" if register else "guest-") + secrets.token_hex(10)
        name = name.strip() if register else "陌生访客"
        db.execute("INSERT INTO people VALUES(?,?,?)",(person,name,json.dumps({"engine":ENGINE,"features":vector}) if register else None))
        if register:
            db.execute("INSERT INTO profiles(person,photo) VALUES(?,?)",(person,thumbnail(raw)))
        return identity(db,person,name)
    row = db.execute("SELECT person FROM logins WHERE token=?", (token,)).fetchone()
    if not row:
        raise ValueError("请先识别或进入访客模式")
    person = row[0]
    if path == "/api/pose-report/latest":
        report = db.execute("SELECT revision,body FROM pose_inbox WHERE token=?", (token,)).fetchone()
        return dict(revision=report[0], report=json.loads(report[1])) if report and report[0].encode() != raw else {}
    if path == "/api/pose-report":
        report = json.loads(raw)
        if not isinstance(report,dict) or not isinstance(report.get("title"),str) or not report["title"].strip():
            raise ValueError("姿态报告缺少标题")
        if any(not isinstance(report[field],list) for field in ("frames","scores","curves","corrections") if field in report):
            raise ValueError("姿态报告数据列表格式无效")
        body = json.dumps(report,ensure_ascii=False,allow_nan=False)
        revision = secrets.token_hex(16)
        db.execute("""INSERT INTO pose_inbox(token,revision,body) VALUES(?,?,?)
            ON CONFLICT(token) DO UPDATE SET revision=excluded.revision,body=excluded.body""", (token,revision,body))
        return dict(revision=revision)
    if path == "/api/current":
        name = db.execute("SELECT name FROM people WHERE id=?", (person,)).fetchone()[0]
        return dict(token=token,userId=person,displayName=name,records=history(db,person))
    if path == "/api/context":
        info = db.execute("SELECT height,weight,goal FROM profiles WHERE person=?",(person,)).fetchone()
        return dict(schemaVersion=1,userId=person,profile=dict(zip(("heightCm","weightKg","goal"), info or (None,None,""))),visits=[r[0] for r in db.execute("SELECT at FROM visits WHERE person=? ORDER BY at DESC",(person,))],workouts=[r for r in history(db,person) if r["source"]=="live"])
    if path == "/api/forget":
        db.execute("DELETE FROM people WHERE id=?", (person,))
        return {}
    if path != "/api/workout":
        raise ValueError("未知接口")
    r = json.loads(raw)
    if not isinstance(r,dict) or r.get("sport") not in ("jump","squat","press") or r.get("source") not in ("live","demo"):
        raise ValueError("训练类型无效")
    if not isinstance(r.get("sessionId"),str) or not 1<=len(r["sessionId"])<=100 or type(r.get("at")) is not int:
        raise ValueError("训练编号或时间无效")
    if not isinstance(r.get("samples"),list) or not r["samples"]:
        raise ValueError("缺少动作记录")
    for s in r["samples"]:
        if not isinstance(s,dict) or type(s.get("value")) not in (float,int) or not math.isfinite(s["value"]) or s["value"]<0:
            raise ValueError("动作数值无效")
    r["user"] = person
    body = json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)
    db.execute("INSERT OR IGNORE INTO workouts VALUES(?,?,?)",(person,r["sessionId"],body))
    if db.execute("SELECT body FROM workouts WHERE person=? AND id=?",(person,r["sessionId"])).fetchone()[0]!=body:
        raise ValueError("该训练编号已保存其他内容")
    return {}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/jump-report/jump.mp4":
            data = (ROOT/"jump-report/jump.mp4").read_bytes()
            size = len(data)
            start, end = 0, size - 1
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", requested)
                if match and any(match.groups()):
                    first, last = match.groups()
                    start = int(first) if first else max(0, size - int(last))
                    end = min(end, int(last)) if first and last else end
                else:
                    start = size
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if requested else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if requested:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            self.wfile.write(data[start:end + 1])
            return
        if self.path in ("/","/index.html"):
            return self.reply(200,(ROOT/"index.html").read_bytes(),"text/html; charset=utf-8")
        if self.path == "/profiles":
            return self.reply(200,(ROOT/"profiles.html").read_bytes(),"text/html; charset=utf-8")
        if self.path in ("/jump-report/report.js", "/jump-report/86.jpg", "/jump-report/114.jpg",
                         "/jump-report/128.jpg", "/jump-report/140.jpg"):
            mime = "text/javascript; charset=utf-8" if self.path.endswith(".js") else "image/jpeg"
            return self.reply(200,(ROOT/self.path[1:]).read_bytes(),mime)
        if self.path == "/starfield.png":
            return self.reply(200,(ROOT/"starfield.png").read_bytes(),"image/png")
        self.send_error(404)

    def do_POST(self):
        try:
            if self.headers.get("Host") not in ("127.0.0.1:8765","localhost:8765") or self.headers.get("Origin") not in (None,"http://"+self.headers.get("Host","")) or self.headers.get("X-Coach")!="1":
                raise ValueError("请求来源无效")
            size = int(self.headers.get("Content-Length",0))
            if not 0<=size<=2000000:
                raise ValueError("数据过大")
            with sqlite3.connect(DB) as db:
                db.execute("PRAGMA foreign_keys=ON")
                path = urlsplit(self.path).path
                raw = self.rfile.read(size)
                if path == "/api/observe":
                    try:
                        result = observe(db,raw,self.headers.get("X-Camera",""),self.headers.get("Authorization",""))
                    except FrameUnavailable:
                        with track_lock:
                            current = tracks.get(self.headers.get("X-Camera",""))
                            if current:
                                current.pop("pending",None)
                        result = {"empty": True}
                else:
                    result = dispatch(db,path,raw,self.headers.get("Authorization",""),
                                      unquote(self.headers.get("X-Name","")))
            status = 200
        except (ValueError,TypeError) as exc:
            result,status = {"error":str(exc)},400
        except Exception:
            import traceback
            traceback.print_exc()
            result,status = {"error":"服务异常，请查看启动终端后重试"},500
        self.reply(status,json.dumps(result,ensure_ascii=False).encode(),"application/json; charset=utf-8")


if __name__ == "__main__":
    if "--models" in sys.argv:
        setup_models()
    else:
        init()
        with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
            address = "http://127.0.0.1:8765/"
            print("服务已启动，请在常用浏览器打开：", address, flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
