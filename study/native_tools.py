import importlib.util
from pathlib import Path
import numpy as np

def load(relative,name):
 p=Path('sources/upstream/mappo')/relative;s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def core():return load('onpolicy/envs/mpe/core.py','released_physics')
def inverse():return load('onpolicy/algorithms/utils/inversenet.py','released_inverse')
def world(core,positions,velocities=None):
 w=core.World();w.size=1;w.agents=[core.Agent() for _ in positions]
 for i,(a,p) in enumerate(zip(w.agents,positions)):
  a.name=str(i);a.collide=False;a.silent=True;a.max_speed=1.3;a.accel=1.;a.state.p_pos=np.array(p,dtype=float);a.state.p_vel=np.zeros(2) if velocities is None else np.array(velocities[i],dtype=float);a.state.c=np.zeros(0);a.action.u=np.zeros(2)
 return w
