import json,random,math
from pathlib import Path
import numpy as np
from native_tools import core,world

def unit(v):return v/max(float(np.linalg.norm(v)),1e-12)
def goals(rng,n):
 out=[]
 while len(out)<n:
  p=np.array([rng.uniform(-.7,.7),rng.uniform(-.7,.7)])
  if all(np.linalg.norm(p-q)>.22 for q in out):out.append(p)
 return np.array(out)
def sample(rng,n):
 g=goals(rng,n);p=np.array([rng.uniform(-.65,.65),rng.uniform(-.65,.65)]);target=rng.randrange(n);sigma=rng.choice([.25,.75]);a=unit(g[target]-p)+np.array([rng.gauss(0,sigma),rng.gauss(0,sigma)])
 return dict(relative=(g-p).tolist(),action=[*a.tolist(),0,0,0],target=target)
Path('study/inputs').mkdir(exist_ok=True)
for split,count,seed in [('train',8192,100001),('validation',1024,200001)]:
 rng=random.Random(seed);Path(f'study/inputs/{split}.json').write_text(json.dumps([sample(rng,3) for _ in range(count)],separators=(',',':'))+'\n')
c=core();scenes=[]
for n in (3,4,6):
 for sigma in (.25,.75):
  for rep in range(16):
   seed=300000+n*10000+int(sigma*100)*100+rep;rng=random.Random(seed);g=goals(rng,n);positions=np.array([[rng.uniform(-.65,.65),rng.uniform(-.65,.65)] for _ in range(n)]);assigned=rng.sample(range(n),n-1);w=world(c,positions[1:]);frames=[]
   for t in range(4):
    before=[a.state.p_pos.tolist() for a in w.agents];vel=[a.state.p_vel.tolist() for a in w.agents];actions=[]
    for a,target in zip(w.agents,assigned):
     u=unit(g[target]-a.state.p_pos)+np.array([rng.gauss(0,sigma),rng.gauss(0,sigma)]);a.action.u=u;actions.append(u.tolist())
    w.step();frames.append(dict(before=before,velocity=vel,actions=actions,after=[a.state.p_pos.tolist() for a in w.agents],after_velocity=[a.state.p_vel.tolist() for a in w.agents]))
   start=[positions[0].tolist()]+[a.state.p_pos.tolist() for a in w.agents];velocities=[[0.,0.]]+[a.state.p_vel.tolist() for a in w.agents];rollouts=[]
   for choice in range(n):
    sim=world(c,start,velocities);trajectory=[[a.state.p_pos.tolist() for a in sim.agents]]
    for t in range(120):
     for a,target in zip(sim.agents,[choice]+assigned):a.action.u=4*(g[target]-a.state.p_pos)-2*a.state.p_vel
     sim.step();trajectory.append([a.state.p_pos.tolist() for a in sim.agents])
    rollouts.append(trajectory)
   scenes.append(dict(id=len(scenes)+1,goals=g.tolist(),sigma=sigma,seed=seed,initial=positions.tolist(),assigned=assigned,frames=frames,rollout_start=start,rollout_velocity=velocities,rollouts=rollouts))
Path('study/inputs/scenes.json').write_text(json.dumps(scenes,separators=(',',':'))+'\n');print('Frozen inputs generated:8192train,1024validation,96nativeWorldscenes/allgoalrollouts')
