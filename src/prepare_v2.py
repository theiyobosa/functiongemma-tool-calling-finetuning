"""Create a separately versioned repaired training set; copy frozen evaluation splits byte-for-byte."""
from pathlib import Path
import json,shutil,hashlib,collections
from jsonschema import Draft202012Validator
from baseline_eval import load_rows
src=Path('prepared_v1');dst=Path('prepared_v2')
assert not dst.exists()
m=json.loads((src/'manifest.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for s in ('train','dev','heldout'):
    assert sha(src/f'{s}.jsonl')==m['files_sha256'][f'{s}.jsonl']
train=load_rows(src/'train.jsonl');repairs=load_rows(Path('data/repair/repaired_rows.jsonl'))
dev=load_rows(src/'dev.jsonl');held=load_rows(src/'heldout.jsonl')
assert len(train)==6977 and len(repairs)==23 and len(dev)==851 and len(held)==862
assert not ({r['request_sha256'] for r in repairs}&{r['request_sha256'] for r in dev+held})
assert not ({r['context_sha256'] for r in repairs}&{r['context_sha256'] for r in train+dev+held})
assert not ({r['row_id'] for r in repairs}&{r['row_id'] for r in train+dev+held})
for r in repairs:
    names={x['function']['name']:x['function']['parameters'] for x in r['tools']}
    assert len(names)==len(r['tools'])
    t=r['target']
    if t['decision']=='call':Draft202012Validator(names[t['tool']]).validate(t['arguments'])
dst.mkdir()
(dst/'train.jsonl').write_bytes((src/'train.jsonl').read_bytes()+Path('data/repair/repaired_rows.jsonl').read_bytes())
for s in ('dev','heldout'):shutil.copy2(src/f'{s}.jsonl',dst/f'{s}.jsonl')
shutil.copy2(Path('data/repair/audit-generated.json'),dst/'repair_audit.json')
m['version']='v2-training-only-contradiction-repair';m['parent_train_sha256']=m['files_sha256']['train.jsonl'];m['added_repaired_training_rows']=len(repairs);m['repaired_source_row_ids']=[r['row_id'] for r in repairs]
m['splits']['train']['rows']=len(train)+len(repairs)
m['splits']['train']['categories']=dict(collections.Counter(r['target']['decision'] for r in train+repairs))
m['splits']['train']['question_groups']=len({r['request_sha256'] for r in train+repairs})
m['files_sha256']={p.name:sha(p) for p in dst.iterdir()}
m['notes'].append('23 source-reviewed training-only contexts added; frozen dev and heldout are byte-identical. No new data source, no heldout tuning.')
m['accepted']=len(train)+len(repairs)+len(dev)+len(held);m['quarantined_original_rows']=m.pop('quarantined')
(dst/'manifest.json').write_text(json.dumps(m,indent=2))
print('Validated',m['splits']['train'],m['files_sha256'])
