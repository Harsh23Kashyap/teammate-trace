import sys,json,io,contextlib,traceback
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path('sources/upstream/mappo').resolve()))
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic_tom import R_Actor_TOM
args=SimpleNamespace(hidden_size=64,gain=.01,use_orthogonal=True,use_policy_active_masks=False,use_naive_recurrent_policy=False,use_recurrent_policy=False,recurrent_N=1,num_adv=0,num_agents=4,num_landmarks=4,scenario_name='simple_landmark')
try:
 with contextlib.redirect_stdout(io.StringIO()):
  actor=R_Actor_TOM(args,[90],None,agent_num=0,train_module=True,agent_type='agent',device=torch.device('cpu'))
  actor(torch.zeros(1,90),torch.zeros(1,1,64),torch.ones(1,1),deterministic=True)
 result=dict(success=True)
except Exception as e:result=dict(success=False,type=type(e).__name__,message=str(e),traceback=traceback.format_exc())
result.update(scope='Unmodified released actor, synthetic shape smoke test, no trained weights or rewards',upstream_pin='8e7513a71b38b6afc4006a618bfdbc0b12afe6fe')
Path('results/native-actor-preflight.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
