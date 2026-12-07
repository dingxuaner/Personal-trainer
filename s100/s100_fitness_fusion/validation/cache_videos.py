"""Extract reproducible S100 BPU poses and inspection sheets from public clips."""
import gzip
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pose_backend import PoseBackend

config=json.loads((ROOT.parent/'config.json').read_text())
backend=PoseBackend(config['model'])
(ROOT/'poses').mkdir(exist_ok=True)
(ROOT/'sheets').mkdir(exist_ok=True)
meta=[]
previous={x['id']:x for x in json.loads((ROOT/'video_metadata.json').read_text())} if (ROOT/'video_metadata.json').exists() else {}
for path in sorted((ROOT/'videos').glob('*.mp4')):
    if (ROOT/'poses'/(path.stem+'.jsonl.gz')).exists() and path.stem in previous:
        meta.append(previous[path.stem]);continue
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(cv2.CAP_PROP_FPS)
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration=total/fps if fps>0 else 0
    record={'id':path.stem,'fps':fps,'frames':total,'width':width,'height':height,'duration':duration}
    if fps<=0 or total<=0:
        record['error']='No video frames';meta.append(record);continue
    # 15fps retains short endpoint holds; timestamps come from video, not CPU time.
    step=max(1,round(fps/15))
    target=ROOT/'poses'/(path.stem+'.jsonl.gz')
    sheets=[]
    sample_indices=set(int(i) for i in np.linspace(0,total-1,15))
    count=0;started=time.monotonic()
    with gzip.open(target,'wt',encoding='utf-8') as out:
        for index in range(total):
            ok,frame=cap.read()
            if not ok:break
            if index in sample_indices:
                thumb=cv2.resize(frame,(320,180))
                cv2.rectangle(thumb,(0,0),(320,23),(20,20,20),-1)
                cv2.putText(thumb,f'{index/fps:.2f}s',(8,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                sheets.append(thumb)
            if index%step:continue
            people,timing=backend.infer(frame)
            out.write(json.dumps({'t':index/fps+.001,'frame':index,'people':people})+'\n');count+=1
    cap.release()
    canvas=np.zeros((3*180,5*320,3),dtype=np.uint8)
    for i,thumb in enumerate(sheets[:15]):canvas[(i//5)*180:(i//5+1)*180,(i%5)*320:(i%5+1)*320]=thumb
    cv2.imwrite(str(ROOT/'sheets'/(path.stem+'.jpg')),canvas)
    record.update(samples=count,elapsed_seconds=round(time.monotonic()-started,2),sample_fps=fps/step)
    meta.append(record)
    (ROOT/'video_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)
(ROOT/'video_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
