import json,math,sys,itertools
from pathlib import Path
import numpy as np
out=Path(sys.argv[1] if len(sys.argv)>1 else 'results/first');scenes=json.load(open('study/inputs/scenes.json'));records=json.load((out/'records.json').open());assert len(records)==384

def softmax(x):
 e=np.exp(x-x.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def linear(x,w,prefix):return x@np.array(w[prefix+'.weight']).T+np.array(w[prefix+'.bias'])
def infer(action,relative,w):
 a=np.maximum(linear(action,w,'action_fc1'),0);a=np.maximum(linear(a,w,'action_fc2'),0);q=linear(a,w,'fc_query');g=np.zeros((len(relative),32));g[:,:2]=relative;g=np.maximum(linear(g,w,'landmark_fc1'),0);g=np.maximum(linear(g,w,'landmark_fc2'),0);k=linear(g,w,'fc_key');return softmax(q@k.T/math.sqrt(32))
def physics(p,v,u):
 v=np.array(v)*.75+np.array(u)*.1;s=float(math.hypot(*v));v=v*(1.3/s) if s>1.3 else v;p=np.clip(np.array(p)+v*.1,-1,1);return p,v
physics_checks=0
for scene in scenes:
 for frame in scene['frames']:
  for p,v,u,saved,savedv in zip(frame['before'],frame['velocity'],frame['actions'],frame['after'],frame['after_velocity']):
   a,b=physics(p,v,u);assert np.max(np.abs(a-saved))<1e-12 and np.max(np.abs(b-savedv))<1e-12;physics_checks+=1
 for choice,trajectory in enumerate(scene['rollouts']):
  p=np.array(scene['rollout_start']);v=np.array(scene['rollout_velocity']);assert np.max(np.abs(p-trajectory[0]))<1e-12
  for saved in trajectory[1:]:
   for i,target in enumerate([choice]+scene['assigned']):p[i],v[i]=physics(p[i],v[i],4*(np.array(scene['goals'][target])-p[i])-2*v[i]);physics_checks+=1
   assert np.max(np.abs(p-saved))<1e-12
inferences=0;max_error=0
weights={seed:json.load((out/f'weights-{seed}.json').open())['weights'] for seed in (11,23,37,53)}
for r in records:
 scene=scenes[r['scene']-1];n=len(scene['goals']);assert r['goals']==n
 probs=[]
 for frame in scene['frames']:
  rows=[]
  for pos,action in zip(frame['before'],frame['actions']):
   rows.append(infer(np.array(action+[0,0,0]),np.array(scene['goals'])-pos,weights[r['seed']]));inferences+=1
  probs.append(rows)
 err=np.max(np.abs(np.array(probs)-r['frame_probabilities']));max_error=max(max_error,float(err));assert err<2e-5
 p=np.array(r['frame_probabilities']);temporal=softmax(np.log(np.maximum(p,1e-12)).sum(0));assert np.max(np.abs(temporal-r['temporal_probabilities']))<1e-12
 known=[]
 for peer in range(n-1):
  values=[]
  for goal in scene['goals']:
   logp=0
   for frame in scene['frames']:
    d=np.array(goal)-frame['before'][peer];d=d/max(math.hypot(*d),1e-12);error=d-frame['actions'][peer];logp-=float(error@error)/(2*scene['sigma']**2)
   values.append(logp)
  known.append(softmax(np.array(values)))
 assert np.max(np.abs(np.array(known)-r['known_probabilities']))<1e-12
 for name,prob in [('single',p[-1]),('temporal',temporal),('known_motion',np.array(known))]:
  vals=np.log(np.maximum(1-prob,1e-12)).sum(0);choice=min(range(n),key=lambda j:(-float(vals[j]),float(np.linalg.norm(np.array(scene['goals'][j])-scene['rollout_start'][0])),j));assert r['scores'][name]['choice']==choice
 assert r['scores']['nearest']['choice']==int(np.argmin(np.linalg.norm(np.array(scene['goals'])-scene['rollout_start'][0],axis=1)))
 assert r['scores']['oracle']['choice']==next(j for j in range(n) if j not in scene['assigned'])
 for name,score in r['scores'].items():
  choice=score['choice'];assert score['intended_coverage']==len(set(scene['assigned']+[choice]));points=scene['rollouts'][choice][-1]
  # Exhaustive injective goal assignments independently check the terminal matching.
  best=0
  for assignment in itertools.permutations(range(n)):
   count=sum(math.dist(points[i],scene['goals'][assignment[i]])<=.08 for i in range(n));best=max(best,count)
  assert score['terminal_coverage']==best
s=json.load((out/'summary.json').open());diff=[r['scores']['temporal']['intended_coverage']-r['scores']['single']['intended_coverage'] for r in records];assert s['temporal_vs_single']==dict(wins=sum(x>0 for x in diff),ties=sum(x==0 for x in diff),losses=sum(x<0 for x in diff),total_coverage_change=sum(diff))
for field,key in [('full_intended_coverage','intended_coverage'),('terminal_full_coverage','terminal_coverage')]:assert s[field]=={name:sum(r['scores'][name][key]==r['goals'] for r in records) for name in ('single','temporal','known_motion','nearest','oracle')}
print(json.dumps(dict(physics_agent_steps=physics_checks,independent_numpy_inferences=inferences,max_probability_error=max_error,model_scene_evaluations=len(records),passed=True)))
