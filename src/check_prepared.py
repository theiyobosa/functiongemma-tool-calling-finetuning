import hashlib,json
from pathlib import Path
from collections import Counter
from jsonschema import Draft202012Validator
base=Path('prepared_v1')
m=json.loads((base/'manifest.json').read_text());all_ids=set();qsets={}
for name,h in m['files_sha256'].items():
 p=base/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==h,name
 rows=[json.loads(l) for l in p.read_text().splitlines()]
 ids={r['row_id'] for r in rows};assert len(ids)==len(rows) and not ids&all_ids;all_ids|=ids
 if name in ('train.jsonl','dev.jsonl','heldout.jsonl'):
  qsets[name]={r['request_sha256'] for r in rows}
  assert len(rows)==m['splits'][name.split('.')[0]]['rows']
  for r in rows:
   tools={t['function']['name']:t['function']['parameters'] for t in r['tools']};assert len(tools)==len(r['tools'])
   for s in tools.values():Draft202012Validator.check_schema(s)
   t=r['target']
   if t['decision']=='call':assert t['tool'] in tools and Draft202012Validator(tools[t['tool']]).is_valid(t['arguments'])
   else:assert t['tool'] is None and t['arguments'] is None
   assert list(r['messages'][0])==['role','content'] and r['messages'][0]['role']=='user'
  print(name,len(rows),dict(Counter(r['target']['decision'] for r in rows)))
 else: print(name,len(rows))
assert len(all_ids)==m['source_rows']
for i,x in enumerate(qsets):
 for y in list(qsets)[i+1:]:assert not qsets[x]&qsets[y]
print('PASS: hashes, partition exclusivity, schema validity and no cross-split normalized-question overlap.')
