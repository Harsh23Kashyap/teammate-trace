import json
from pathlib import Path
scenes=json.load(open('study/inputs/scenes.json'));records=json.load(open('results/first/records.json'));groups={}
for key,subset in [('all',records)]+[(f'goals_{g}',[r for r in records if r['goals']==g]) for g in (3,4,6)]+[(f'noise_{v}',[r for r in records if r['sigma']==v]) for v in (.25,.75)]:
 counts={name:dict(correct=0,total=0) for name in ('single','temporal','known_motion')}
 for r in subset:
  true=scenes[r['scene']-1]['assigned']
  for name,probs in [('single',r['frame_probabilities'][3]),('temporal',r['temporal_probabilities']),('known_motion',r['known_probabilities'])]:
   for y,row in zip(true,probs):counts[name]['total']+=1;counts[name]['correct']+=max(range(len(row)),key=lambda j:row[j])==y
 groups[key]=dict(model_scene_pairs=len(subset),goal_inference=counts,full_coverage={name:sum(r['scores'][name]['terminal_coverage']==r['goals'] for r in subset) for name in ('single','temporal','known_motion','nearest','oracle')})
Path('results/secondary.json').write_text(json.dumps(groups,indent=2)+'\n');print(json.dumps(groups['all']))
