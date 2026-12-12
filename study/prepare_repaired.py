from pathlib import Path
import shutil,hashlib,json
source=Path('sources/upstream/mappo');target=Path('build/repaired-mappo');shutil.copytree(source,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
patches={
 'onpolicy/algorithms/utils/tom.py': [('weight_matrix = torch.zeros(n, 4*n)','weight_matrix = torch.zeros(n, input_dim)')],
 'onpolicy/algorithms/r_mappo/algorithm/r_actor_critic_tom.py':[
 ('        obs = c\n','        obs = obs.view(obs.size(0), int(self.obs_shape / 2), 2)\n'),
 ('self.imagined_we = TOM_Initialization(input_dim = (self.num_agent+1+self.num_landmarks)*3, output_dim = (self.num_agent+1+self.num_landmarks))','same_type_count = self.num_agent if self.scenario == "simple_landmark" else (self.num_wolf if self.agent_type == "wolf" else self.num_sheep)\n        self.imagined_we = TOM_Initialization(input_dim = (self.num_agent+1+self.num_landmarks)*same_type_count, output_dim = (self.num_agent+1+self.num_landmarks))')]
}
proof=[]
for name,changes in patches.items():
 p=target/name;text=p.read_text()
 for old,new in changes:
  assert text.count(old)==1,(name,old);text=text.replace(old,new)
 p.write_text(text);proof.append(dict(file=name,source_sha256=hashlib.sha256((source/name).read_bytes()).hexdigest(),repaired_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),replacements=len(changes)))
Path('results/repair-source-map.json').write_text(json.dumps(dict(patches=proof,scope='Local preparation repairs only; no trained checkpoint or reward claim'),indent=2)+'\n')
