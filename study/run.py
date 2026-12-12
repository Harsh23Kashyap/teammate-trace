import sys,json,random,math
from pathlib import Path
import numpy as np
import torch
from native_tools import inverse
out=Path(sys.argv[1] if len(sys.argv)>1 else 'results/first');out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
train=json.load(open('study/inputs/train.json'));validation=json.load(open('study/inputs/validation.json'));scenes=json.load(open('study/inputs/scenes.json'))

def features(rows):
 action=torch.tensor([r['action'] for r in rows],dtype=torch.float32);g=len(rows[0]['relative']);landmark=torch.zeros(len(rows),g,32);landmark[:,:,:2]=torch.tensor([r['relative'] for r in rows]);return action,torch.zeros(len(rows),0,32),landmark,torch.zeros(len(rows),32)
def predict(model,rows):
 weights,_,_=model(*features(rows));p=weights[:,1:-1];return p/p.sum(dim=1,keepdim=True)
def softmax(x):
 x=np.array(x,dtype=float);x=x-x.max(axis=-1,keepdims=True);e=np.exp(x);return e/e.sum(axis=-1,keepdims=True)
def choose(probs,scene):
 score=np.log(np.maximum(1-np.array(probs),1e-12)).sum(axis=0);p=np.array(scene['rollout_start'][0]);return min(range(len(scene['goals'])),key=lambda j:(-float(score[j]),float(np.linalg.norm(p-np.array(scene['goals'][j]))),j))
def matching(points,goals):
 occupied={}
 def visit(i,seen):
  for j,g in enumerate(goals):
   if j in seen or np.linalg.norm(np.array(points[i])-g)>.08:continue
   seen.add(j)
   if j not in occupied or visit(occupied[j],seen):occupied[j]=i;return True
  return False
 return sum(visit(i,set()) for i in range(len(points)))
records=[];native=inverse()
for seed in (11,23,37,53):
 torch.manual_seed(seed);rng=random.Random(700000+seed);model=native.InverseNet_Landmark(32,32,32,0,seed);optimizer=torch.optim.Adam(model.parameters(),lr=.001);losses=[]
 for step in range(500):
  rows=[train[rng.randrange(len(train))] for _ in range(128)];p=predict(model,rows);labels=torch.tensor([r['target'] for r in rows]);loss=-torch.log(p[torch.arange(128),labels].clamp_min(1e-12)).mean();optimizer.zero_grad();loss.backward();optimizer.step()
  if step%25==0 or step==499:losses.append([step,float(loss.detach())])
 weights={name:v.detach().tolist() for name,v in model.state_dict().items()};(out/f'weights-{seed}.json').write_text(json.dumps(dict(seed=seed,weights=weights,losses=losses),separators=(',',':'))+'\n');model.eval()
 with torch.no_grad():
  v=predict(model,validation);validation_accuracy=float((v.argmax(1)==torch.tensor([r['target'] for r in validation])).float().mean())
  for scene in scenes:
   n=len(scene['goals']);rows=[]
   for frame in scene['frames']:
    for pos,action in zip(frame['before'],frame['actions']):rows.append(dict(action=action+[0,0,0],relative=(np.array(scene['goals'])-pos).tolist()))
   p=predict(model,rows).numpy().reshape(4,n-1,n);single=p[-1];temporal=softmax(np.log(np.maximum(p,1e-12)).sum(axis=0));logs=np.zeros((n-1,n))
   for frame in scene['frames']:
    for i,(pos,action) in enumerate(zip(frame['before'],frame['actions'])):
     delta=np.array(scene['goals'])-pos;directions=delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-12);logs[i]-=((directions-action)**2).sum(axis=1)/(2*scene['sigma']**2)
   known=softmax(logs);policies={'single':choose(single,scene),'temporal':choose(temporal,scene),'known_motion':choose(known,scene),'nearest':int(np.argmin(np.linalg.norm(np.array(scene['goals'])-scene['rollout_start'][0],axis=1))),'oracle':next(j for j in range(n) if j not in scene['assigned'])}
   scores={name:dict(choice=j,intended_coverage=len(set(scene['assigned']+[j])),terminal_coverage=matching(scene['rollouts'][j][-1],np.array(scene['goals']))) for name,j in policies.items()}
   records.append(dict(seed=seed,scene=scene['id'],goals=n,sigma=scene['sigma'],frame_probabilities=p.tolist(),temporal_probabilities=temporal.tolist(),known_probabilities=known.tolist(),validation_accuracy=validation_accuracy,scores=scores))
 print('Completed model seed',seed,flush=True)
diff=[r['scores']['temporal']['intended_coverage']-r['scores']['single']['intended_coverage'] for r in records]
summary=dict(scenes=96,model_seeds=4,paired_evaluations=len(records),temporal_vs_single=dict(wins=sum(x>0 for x in diff),ties=sum(x==0 for x in diff),losses=sum(x<0 for x in diff),total_coverage_change=sum(diff)),full_intended_coverage={name:sum(r['scores'][name]['intended_coverage']==r['goals'] for r in records) for name in ('single','temporal','known_motion','nearest','oracle')},terminal_full_coverage={name:sum(r['scores'][name]['terminal_coverage']==r['goals'] for r in records) for name in ('single','temporal','known_motion','nearest','oracle')},scope='New supervised native inverse networks on authored coordinates and native physics; not paper RL or pretrained model results')
(out/'records.json').write_text(json.dumps(records,separators=(',',':'))+'\n');(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
