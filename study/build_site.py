import json,hashlib
from pathlib import Path
scenes=json.load(open('study/inputs/scenes.json'));records=json.load(open('results/first/records.json'));index=[]
for scene in scenes:
 models=[r for r in records if r['scene']==scene['id']];body=(json.dumps(dict(scene=scene,models=models),separators=(',',':'))+'\n').encode();name=f"cases/{scene['id']:03}.json";Path('website',name).write_bytes(body);index.append(dict(id=scene['id'],goals=len(scene['goals']),sigma=scene['sigma'],file=name,sha256=hashlib.sha256(body).hexdigest(),regressions=sum(r['scores']['temporal']['intended_coverage']<r['scores']['single']['intended_coverage'] for r in models)))
Path('website/index.json').write_text(json.dumps(dict(cases=index,summary=json.load(open('results/first/summary.json'))),separators=(',',':'))+'\n')
