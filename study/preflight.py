import contextlib,hashlib,importlib.util,io,json
from pathlib import Path
import torch
root=Path('sources/upstream');p=root/'mappo/onpolicy/algorithms/utils/tom.py';spec=importlib.util.spec_from_file_location('released_tom',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
results=[]
for blocks in (2,3,4,5):
 with contextlib.redirect_stdout(io.StringIO()):model=module.TOM_Initialization(input_dim=blocks*7,output_dim=7)
 try:
  output=model(torch.zeros(1,blocks*7));result=dict(blocks=blocks,declared_input=blocks*7,actual_weight_shape=list(model.fc.weight.shape),success=True,output_shape=list(output.shape))
 except RuntimeError as e:result=dict(blocks=blocks,declared_input=blocks*7,actual_weight_shape=list(model.fc.weight.shape),success=False,error=str(e))
 results.append(result)
result=dict(upstream_pin='8e7513a71b38b6afc4006a618bfdbc0b12afe6fe',torch=torch.__version__,device='CPU',tests=results,scope='Native initialization shape smoke test, not trained inference or reward evaluation',source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
Path('results/native-initializer-preflight.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
