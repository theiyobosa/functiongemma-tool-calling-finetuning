"""Prepare attributable When2Call preference data. No tools or models are executed."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, ast, hashlib, json, re
import pandas as pd
from jsonschema import Draft202012Validator

LABELS=('call','clarify','cannot')
NEG=re.compile(r"\b(?:unable|cannot|can[’']t|do not have|don[’']t have|not able|not capable|not designed|not possible|beyond my|lack(?:ing)? (?:the |access|ability))\b",re.I)
ASK=re.compile(r"\?|\b(?:please (?:provide|specify|share|enter|confirm|give|tell|indicate|clarify)|(?:need|required|require) (?:you to|the|more|a |an |your|additional|specific)|could you|can you|would you|what (?:is|are|would|do|type|kind)|which (?:one|type))",re.I)
def canon(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def sha(v):return hashlib.sha256(v.encode('utf-8')).hexdigest()
def norm(q):return re.sub(r'\s+',' ',q.casefold().strip())
def unpack(tools):return [json.loads(x) if isinstance(x,str) else dict(x) for x in tools]
def context(q,ts):return sha(canon([norm(q),sorted(canon(t) for t in ts)]))
def parse_target(s):
    match=re.fullmatch(r'\s*<TOOLCALL>\s*(.*?)\s*</TOOLCALL>\s*',s,re.S)
    if match:
        val=json.loads(match[1])
        if not isinstance(val,list) or len(val)!=1 or not isinstance(val[0].get('arguments'),dict): raise ValueError('invalid_call')
        return 'call',val[0],'structured_tag'
    if '<TOOLCALL>' in s or '</TOOLCALL>' in s:raise ValueError('malformed_tag')
    neg,ask=bool(NEG.search(s)),bool(ASK.search(s))
    if neg and not ask:return 'cannot',None,'wording_heuristic'
    if ask and not neg:return 'clarify',None,'wording_heuristic'
    raise ValueError('ambiguous_text_label')
def type_schema(raw):
    raw=str(raw).split(', optional')[0].strip()
    def visit(node):
        if isinstance(node,ast.Name):
            names={'str':'string','string':'string','int':'integer','integer':'integer','float':'number','number':'number','bool':'boolean','boolean':'boolean','dict':'object','object':'object','list':'array','tuple':'array','array':'array','set':'array'}
            k=node.id.lower()
            if k not in names:raise ValueError('unsupported_type:'+raw)
            return {'type':names[k],**({'uniqueItems':True} if k=='set' else {})}
        if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name):
            k=node.value.id.lower()
            if k=='list':return {'type':'array','items':visit(node.slice)}
            if k=='tuple':
                if not isinstance(node.slice,ast.Tuple):raise ValueError('unsupported_tuple')
                a=[visit(x) for x in node.slice.elts]
                if not all(x==a[0] for x in a):raise ValueError('heterogeneous_tuple')
                return {'type':'array','items':a[0],'minItems':len(a),'maxItems':len(a)}
            if k=='union':
                if not isinstance(node.slice,ast.Tuple):raise ValueError('unsupported_union')
                a=[visit(x) for x in node.slice.elts]
                # int is a subset of number; retain exact meaning without unnecessary anyOf.
                if {x.get('type') for x in a}=={'integer','number'}:return {'type':'number'}
                return {'anyOf':a}
        raise ValueError('unsupported_type:'+raw)
    return visit(ast.parse(raw,mode='eval').body)
def normalize_tool(x,stats):
    name=x['name']
    if not isinstance(name,str) or not name:raise ValueError('invalid_tool_name')
    raw=x['parameters'];props={}
    for k,v in raw.get('properties',{}).items():
        typ=type_schema(v['type']); y={**typ,'description':v.get('description','')}
        if 'default' in v:
            default=v['default']
            if Draft202012Validator(typ).is_valid(default):
                y['default']=default;stats['valid_defaults_retained']+=1
            else:
                # Preserve the declared value as text; do not invent a type-correct value.
                y['description']+=((' ' if y['description'] else '')+'Source-declared default: '+canon(default)+'.')
                stats['incompatible_defaults_preserved_as_text']+=1
        for opt in ('enum','minimum','maximum','minLength','maxLength','pattern'):
            if opt in v:y[opt]=v[opt]
        props[k]=y
    required=x.get('required',raw.get('required',[])) or []
    if set(required)-set(props):raise ValueError('undefined_required_key')
    param={'type':'object','properties':props,'required':required,'additionalProperties':False}
    Draft202012Validator.check_schema(param)
    return {'type':'function','function':{'name':name,'description':x.get('description',''),'parameters':param}}
def clean(pref,official,out):
    df=pd.read_parquet(pref);test=pd.read_parquet(official)
    test_questions={norm(x) for x in test.question}; test_names={x['name'] for ts in test.tools for x in unpack(ts)}
    originals=[]; groups=defaultdict(set)
    for ix,r in enumerate(df.itertuples(index=False)):
        q=r.messages[0]['content'];ts=unpack(r.tools);choice=r.chosen_response['content'];k=context(q,ts)
        groups[k].add(choice); originals.append((ix,q,ts,choice,k,r.rejected_response['content']))
    conflicts={k for k,v in groups.items() if len(v)>1}
    accepted=[]; quarantined=[]; dropped=[]; seen=set();stats=Counter()
    for ix,q,ts,choice,k,rejected in originals:
        reasons=[]; category=None;call=None;prov=None;tools=None; this=Counter()
        if k in conflicts:reasons.append('conflicting_targets_same_context')
        if norm(q) in test_questions:reasons.append('matches_official_test_question')
        names=[x['name'] for x in ts]
        if len(set(names))!=len(names):reasons.append('duplicate_tool_name')
        try: category,call,prov=parse_target(choice)
        except (ValueError,TypeError,KeyError) as e:reasons.append(str(e))
        try:tools=[normalize_tool(x,this) for x in ts]
        except (ValueError,TypeError,KeyError,SyntaxError) as e:reasons.append('schema_normalization:'+str(e))
        if category=='call' and tools is not None:
            matched=[x['function'] for x in tools if x['function']['name']==call['name']]
            if len(matched)!=1:reasons.append('invalid_or_ambiguous_selected_tool')
            else:
                errs=list(Draft202012Validator(matched[0]['parameters']).iter_errors(call['arguments']))
                for err in errs:
                    reasons.append('call_schema:'+str(err.validator))
        if reasons:
            quarantined.append({'row_id':ix,'context_sha256':k,'category_guess':category,'reasons':sorted(set(reasons))});continue
        if k in seen:
            dropped.append({'row_id':ix,'context_sha256':k,'reason':'duplicate_context_same_target'});continue
        seen.add(k);stats.update(this)
        target={'decision':category,'tool':call['name'] if call else None,'arguments':call['arguments'] if call else None,'assistant_text':choice if not call else None}
        accepted.append({'row_id':ix,'source':'nvidia/When2Call','config':'train_pref','source_split':'train','source_license':'CC-BY-4.0','context_sha256':k,'request_sha256':sha(norm(q)),'messages':[{'role':'user','content':q}],'tools':tools,'target':target,'label_provenance':prov})
    # Stable group split by normalized question, not row order. Freeze the split before measuring anything.
    splits=defaultdict(list)
    for row in accepted:
        bucket=int(sha('when2call-v1-dec25-2026:'+row['request_sha256'])[:12],16)%100
        split='train' if bucket<80 else ('dev' if bucket<90 else 'heldout')
        splits[split].append(row)
    qsets={k:{x['request_sha256'] for x in vs} for k,vs in splits.items()}
    for x in qsets:
        for y in qsets:
            if x!=y:assert not(qsets[x]&qsets[y])
    train_names={x['target']['tool'] for x in splits['train'] if x['target']['decision']=='call'}
    assert len(accepted)+len(quarantined)+len(dropped)==len(df)
    out.mkdir(parents=True,exist_ok=True)
    def write(name,rows):
        dest=out/name
        dest.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf-8')
        return hashlib.sha256(dest.read_bytes()).hexdigest()
    files={}
    for k in ('train','dev','heldout'):files[k+'.jsonl']=write(k+'.jsonl',splits[k])
    files['quarantine.jsonl']=write('quarantine.jsonl',quarantined)
    files['duplicates.jsonl']=write('duplicates.jsonl',dropped)
    # Explicit evaluation metadata: known/unknown tool slice based only on positive training tool names.
    manifest={'source':'https://huggingface.co/datasets/nvidia/When2Call','license':'CC-BY-4.0','raw_pref_sha256':hashlib.sha256(pref.read_bytes()).hexdigest(),'raw_official_mcq_sha256':hashlib.sha256(official.read_bytes()).hexdigest(),'source_rows':len(df),'accepted':len(accepted),'quarantined':len(quarantined),'duplicate_rows_removed':len(dropped),'quarantine_reason_counts':dict(Counter(x for q in quarantined for x in q['reasons'])),'normalized_defaults':dict(stats),'splits':{k:{'rows':len(v),'categories':dict(Counter(r['target']['decision'] for r in v)),'question_groups':len(qsets[k]),'calls_with_tool_unseen_in_train':sum(r['target']['decision']=='call' and r['target']['tool'] not in train_names for r in v)} for k,v in splits.items()},'test_overlap_q_count':sum(norm(r['messages'][0]['content']) in test_questions for r in accepted),'split_rule':'sha256(salt + normalized_question_sha256) % 100, train<80 dev<90 else heldout','files_sha256':files,'notes':['All changed schemas preserve source descriptions and compatible default values; incompatible defaults move into description as source-declared text.','No missing arguments are invented. All incompatible, duplicate-name or contradictory context rows are quarantined rather than corrected.','Noncall labels are wording heuristics. They are not human-gold judgments.','Official test preserved separately; exclusions based only on normalized question, not evaluation outcomes.','No actual tools are executed.']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pref',type=Path,default=Path('data/raw/train_pref.parquet'));p.add_argument('--official',type=Path,default=Path('data/raw/test_mcq.parquet'));p.add_argument('--out',type=Path,default=Path('prepared_v1'));a=p.parse_args();clean(a.pref,a.official,a.out)
