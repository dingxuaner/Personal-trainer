"""Replay cached BPU keypoints through a chosen version of the fusion code."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

parser=argparse.ArgumentParser()
parser.add_argument('--project',required=True)
parser.add_argument('--tag',required=True)
args=parser.parse_args()
ROOT=Path(__file__).resolve().parent
project=Path(args.project).resolve()
sys.path.insert(0,str(project))
from fusion_analysis import FusionCoach,recognize,select_highest,usable

config=json.loads((project/'config.json').read_text())
metadata={x['id']:x for x in json.loads((ROOT/'video_metadata.json').read_text())}
if (ROOT/'variant_metadata.json').exists():metadata.update({x['id']:x for x in json.loads((ROOT/'variant_metadata.json').read_text())})
results=[]
for cache in sorted((ROOT/'poses').glob('*.jsonl.gz')):
    video=metadata[cache.name.removesuffix('.jsonl.gz')]
    coach=FusionCoach(config)
    labels=Counter();raw_labels=Counter();phases=Counter();events=[];last_counts={};previous_target_change=0
    timeline=[]
    with gzip.open(cache,'rt',encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            person,status=coach.update(row['people'],video['width'],video['height'],row['t'])
            labels[status['exercise']]+=1
            winner=select_highest(row['people'],config['selection']['person_confidence'])
            raw=recognize(winner,video['width'],video['height'],config)[0] if usable(winner) else 'no_pose'
            raw_labels[raw]+=1
            phases[status['exercise']+':'+status['phase']]+=1
            counts={k:v['total'] for k,v in status['counts'].items()}
            if last_counts and counts!=last_counts:
                events.append({'t':round(row['t'],3),'result':status['history'][-1]})
            last_counts=counts
            timeline.append({'t':round(row['t'],3),'label':status['exercise'],'raw':raw,
                             'phase':status['phase'],'feedback':status['feedback'],'metrics':status['metrics'],
                             'target_changes':status['target_changes'],'confidence':status['target_confidence']})
    result={'id':video['id'],'frames':sum(labels.values()),'labels':dict(labels),'raw_labels':dict(raw_labels),
            'counts':status['counts'],'events':events,'target_changes':status['target_changes'],'phases':dict(phases)}
    results.append(result)
    print(json.dumps({k:result[k] for k in ['id','raw_labels','counts','target_changes']},ensure_ascii=False),flush=True)
    (ROOT/'reports').mkdir(exist_ok=True)
    with gzip.open(ROOT/'reports'/(args.tag+'_'+video['id']+'_timeline.jsonl.gz'),'wt',encoding='utf-8') as f:
        for row in timeline:f.write(json.dumps(row,ensure_ascii=False)+'\n')
(ROOT/'reports'/(args.tag+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
