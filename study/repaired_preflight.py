import sys,json,contextlib,io
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path('build/repaired-mappo').resolve()))
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic_tom import R_Actor_TOM
rows=[]
for n in (2,3,4):
 g=2*n+1;dim=2*(g+(n-1)*(g+3));args=SimpleNamespace(hidden_size=64,gain=.01,use_orthogonal=True,use_policy_active_masks=False,use_naive_recurrent_policy=False,use_recurrent_policy=False,recurrent_N=1,num_adv=0,num_agents=n,num_landmarks=n,scenario_name='simple_landmark')
 torch.manual_seed(91+n)
 try:
  with contextlib.redirect_stdout(io.StringIO()):
   model=R_Actor_TOM(args,[dim],None,0,True,'agent');obs=torch.randn(5,dim);rnn=torch.zeros(5,1,64);mask=torch.ones(5,1);action,logp,state=model(obs,rnn,mask,deterministic=True)
   eval_logp,entropy=model.evaluate_actions(obs,rnn,action,mask)
  assert action.shape==(5,5) and torch.isfinite(action).all();assert torch.allclose(logp,eval_logp,atol=1e-6)
  rows.append(dict(agents=n,success=True,input_width=dim,action_shape=list(action.shape),forward_evaluate_logp_agrees=True))
 except Exception as e:rows.append(dict(agents=n,success=False,input_width=dim,error=type(e).__name__+': '+str(e)))
result=dict(scope='Random initialization and authored tensor smoke test only; no task reward or trained checkpoint',tests=rows);Path('results/repaired-actor-preflight.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
