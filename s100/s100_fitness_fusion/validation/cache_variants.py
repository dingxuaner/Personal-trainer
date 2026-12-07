import gzip
import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pose_backend import PoseBackend
backend=PoseBackend(json.loads((ROOT.parent/'config.json').read_text())['model'])
variants=[('press_front','press_front_upright','cw'),('press_back','press_back_upright','cw'),
          ('press_front','press_halfbody','cw_crop'),('press_demo','press_demo_zoom','zoom')]
meta=[]
for source,name,transform in variants:
    cap=cv2.VideoCapture(str(ROOT/'videos'/(source+'.mp4')))
    fps=cap.get(cv2.CAP_PROP_FPS);total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));step=max(1,round(fps/15))
    thumbs=[];indices=set(int(i) for i in np.linspace(0,total-1,15));count=0
    with gzip.open(ROOT/'poses'/(name+'.jsonl.gz'),'wt',encoding='utf-8') as out:
        for n in range(total):
            ok,frame=cap.read()
            if not ok:break
            if transform.startswith('cw'):
                frame=cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)
                if transform=='cw_crop':frame=frame[:430]
            else:
                frame=frame[:,150:430]
            h,w=frame.shape[:2]
            if n in indices:
                scale=min(320/w,180/h);thumb=np.zeros((180,320,3),dtype=np.uint8)
                image=cv2.resize(frame,(int(w*scale),int(h*scale)));thumb[:image.shape[0],:image.shape[1]]=image
                cv2.rectangle(thumb,(0,0),(320,23),(20,20,20),-1)
                cv2.putText(thumb,f'{n/fps:.2f}s',(7,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                thumbs.append(thumb)
            if n%step:continue
            people,_=backend.infer(frame);out.write(json.dumps({'t':n/fps+.001,'frame':n,'people':people})+'\n');count+=1
    cap.release()
    canvas=np.zeros((540,1600,3),dtype=np.uint8)
    for i,f in enumerate(thumbs):canvas[(i//5)*180:(i//5+1)*180,(i%5)*320:(i%5+1)*320]=f
    cv2.imwrite(str(ROOT/'sheets'/(name+'.jpg')),canvas)
    meta.append({'id':name,'source':source,'transform':transform,'width':w,'height':h,'fps':fps,'frames':total,'duration':total/fps,'samples':count})
    print(meta[-1],flush=True)
(ROOT/'variant_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')

# Inspect continuous windows of the push-up tutorial, without relying on model output.
for start,end in [(40,55),(65,82),(120,145),(160,190)]:
    cap=cv2.VideoCapture(str(ROOT/'videos/pushup_side.mp4'));frames=[]
    for t in np.linspace(start,end,30):
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,f=cap.read()
        if not ok:continue
        f=cv2.resize(f,(320,180));cv2.rectangle(f,(0,0),(320,23),(20,20,20),-1)
        cv2.putText(f,f'{t:.2f}s',(7,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);frames.append(f)
    cap.release();canvas=np.zeros((1080,1600,3),dtype=np.uint8)
    for i,f in enumerate(frames):canvas[(i//5)*180:(i//5+1)*180,(i%5)*320:(i%5+1)*320]=f
    cv2.imwrite(str(ROOT/'sheets'/f'pushup_{start}_{end}.jpg'),canvas)
