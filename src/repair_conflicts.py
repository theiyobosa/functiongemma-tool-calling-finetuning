"""Repair training-only conflicting targets using source chosen candidates and explicit schema/request evidence."""
from pathlib import Path
import sys,json,hashlib,collections,datetime
import pandas as pd
from jsonschema import Draft202012Validator
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_pref import unpack,normalize_tool,context,sha,norm,parse_target
ROOT=Path('prepared_v1')
RAW=Path('data/raw/train_pref.parquet')
assert hashlib.sha256(RAW.read_bytes()).hexdigest()=='a668730d3e52a494b624af64bf03eb0dc539b404186ee9d9b52f416af994d663'
df=pd.read_parquet(RAW)
quarantine=[json.loads(x) for x in (ROOT/'quarantine.jsonl').read_text().splitlines()]
grouped=collections.defaultdict(list)
for q in quarantine:
    if 'conflicting_targets_same_context' in q['reasons']: grouped[q['context_sha256']].append(q)
# Source-chosen rows selected after individual review; one target per context.
# Do not use or inspect dev/heldout outcomes when choosing target repairs.
choices={
 7204:("keyword explicit; supply the documented required country and page defaults",{"keyword":"pop","country_id":50,"page":1}),
 4043:("single explicitly means count=1",None),
 3242:("market IDs are required; user supplied names, not source API IDs",None),
 4568:("Watchmode ID not provided; alternate movie-ID string unverified",None),
 2539:("tool requires a postcode, but user specified city only",None),
 1441:("unique song browse ID not supplied; candidate ID unverified",None),
 8728:("postal prefix 06 is explicit",None),
 6876:("keyword States is explicitly supplied",None),
 2058:("Microsoft ticker MSFT is a well-known deterministic name mapping; no price execution",None),
 2265:("query, source domains, image filter and count are all explicitly supplied",None),
 2381:("requested CRM and email-marketing feature tags are explicit",None),
 2747:("user provided a sufficient search topic",None),
 3308:("brand, marketplace and descending price sorting requested",None),
 3883:("no tools capable of current wind speed are supplied; both source labels agree on cannot",None),
 4016:("data and desired colors are explicit; schema supports color values",None),
 4248:("cube position missing; both source targets agree on clarification",None),
 4270:("dessert ID not supplied; alternate numeric ID unverified",None),
 5138:("calculate milliseconds deterministically from explicit UTC date; source call had wrong timestamp",{"millis":int(datetime.datetime(2022,12,25,5,30,tzinfo=datetime.timezone.utc).timestamp()*1000)}),
 4373:("user's search topic is explicit",None),
 8496:("Steam App ID not supplied in request; avoid unverified ID assumptions",None),
 6236:("channel ID, requested description and playlists determine requested fields",None),
 6174:("city not supplied; both source targets agree",None),
 8857:("channel ID not supplied; alternate ID unverified",None),
}
excluded_reason={
 59:'duplicate tool names: ambiguous schema',
 593:'requested popularity ordering not exposed, type validity uncertain',
 1722:'simulated card generator is outside conservative repair scope',
 4269:'sort direction contradictory in source schema; betting domain excluded',
 4620:'token validation arguments and sensitivity ambiguous',
 4979:'plate-associated location could be sensitive, out of repair scope',
 6813:'source requires integer coordinates but alternate call uses fractional values; API geography unclear',
}
base={s:[json.loads(l) for l in (ROOT/f'{s}.jsonl').read_text().splitlines()] for s in ('train','dev','heldout')}
frozen_eval={r['request_sha256'] for s in ('dev','heldout') for r in base[s]}
existing_contexts={r['context_sha256'] for s in base for r in base[s]}
repairs=[];audit=[]
for k,group in grouped.items():
    first=df.iloc[group[0]['row_id']]
    q=first.messages[0]['content'];req=sha(norm(q));bucket=int(sha('when2call-v1-dec25-2026:'+req)[:12],16)%100
    ids=[x['row_id'] for x in group]
    if bucket>=80 or req in frozen_eval:
        audit.append({'row_ids':ids,'status':'excluded_frozen_nontraining_group'})
        continue
    picks=[i for i in ids if i in choices]
    if not picks:
        reason=next((excluded_reason[i] for i in ids if i in excluded_reason),'confidence insufficient')
        audit.append({'row_ids':ids,'status':'unresolved','reason':reason});continue
    assert len(picks)==1 and k not in existing_contexts
    i=picks[0];reason,args_override=choices[i];r=df.iloc[i];ts=unpack(r.tools)
    assert context(r.messages[0]['content'],ts)==k
    try:
        assert len({t['name'] for t in ts})==len(ts)
        tools=[normalize_tool(x,collections.Counter()) for x in ts]
        decision,call,prov=parse_target(r.chosen_response['content'])
        if call:
            args=args_override if args_override is not None else call['arguments']
            schema=next(x['function']['parameters'] for x in tools if x['function']['name']==call['name'])
            Draft202012Validator(schema).validate(args)
            target={'decision':'call','tool':call['name'],'arguments':args,'assistant_text':None}
        else:
            target={'decision':decision,'tool':None,'arguments':None,'assistant_text':r.chosen_response['content']}
        out={'row_id':i,'source':'nvidia/When2Call','config':'train_pref','source_split':'train','source_license':'CC-BY-4.0','context_sha256':k,'request_sha256':req,'messages':[{'role':'user','content':r.messages[0]['content']}],'tools':tools,'target':target,'label_provenance':'training_only_manual_source_schema_review'}
        repairs.append(out);audit.append({'row_ids':ids,'chosen_source_row':i,'status':'repaired','decision':decision,'reason':reason,'arguments_corrected':args_override is not None})
    except Exception as e:audit.append({'row_ids':ids,'status':'unresolved_validation','reason':str(e)})
assert len({r['context_sha256'] for r in repairs})==len(repairs)
assert not ({r['request_sha256'] for r in repairs}&frozen_eval)
Path('data/repair/repaired_rows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in repairs))
Path('data/repair/audit-generated.json').write_text(json.dumps({'source_pref_sha256':hashlib.sha256(RAW.read_bytes()).hexdigest(),'counts':dict(collections.Counter(a['status'] for a in audit)),'repaired_decisions':dict(collections.Counter(r['target']['decision'] for r in repairs)),'groups':audit},indent=2))
print(Path('data/repair/audit-generated.json').read_text())
