"""Evaluate manually annotated intervals, keeping count and assessment separate."""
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
from fusion_analysis import FusionCoach
cfg=json.loads((project/'config.json').read_text())
metadata={r['id']:r for file in ['video_metadata.json','variant_metadata.json'] for r in json.loads((ROOT/file).read_text())}
annotation=json.loads((ROOT/'annotations.json').read_text())
results=[]
for case in annotation['cases']:
    video=metadata[case['video']]
    engine=FusionCoach(cfg);labels=Counter();last=None
    for line in gzip.open(ROOT/'poses'/(case['video']+'.jsonl.gz'),'rt',encoding='utf-8'):
        row=json.loads(line)
        if not case.get('start',0)<=row['t']<=case.get('end',float('inf')):continue
        person,last=engine.update(row['people'],video['width'],video['height'],row['t'])
        labels[last['exercise']]+=1
    counts={k:v['total'] for k,v in last['counts'].items()}
    predicted=sum(counts.values()) if case['exercise']=='none' else counts[case['exercise']]
    wrong=sum(n for k,n in counts.items() if case['exercise']!='none' and k!=case['exercise'])
    r={**case,'predicted_count':predicted,'counts':last['counts'],'wrong_exercise_reps':wrong,
       'count_matches':predicted==case['expected_count'] and wrong==0,
       'frame_labels':dict(labels),'events':last['history'],'last_feedback':last['feedback']}
    results.append(r);print(case['id'],case['expected_count'],predicted,'OK' if r['count_matches'] else 'MISMATCH',flush=True)
out={'tag':args.tag,'method':annotation['description'],'cases':results,
     'count_cases_matched':sum(r['count_matches'] for r in results),'count_cases_total':len(results)}
(ROOT/'reports'/(args.tag+'_annotated.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
