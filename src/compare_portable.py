"""Paired GPU/CPU protected comparison; never select a checkpoint by heldout."""
import argparse,collections,json
from pathlib import Path
from baseline_eval import load_rows
from train_lora import sha
p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--fine',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
orig=json.loads((args.original/'metrics.json').read_text());fine=json.loads((args.fine/'metrics.json').read_text())
for m in (orig,fine):
    assert m['rows']==862 and m['run']['split']=='heldout' and m['run']['limit'] is None
    assert m['run']['data_sha256']==sha(Path('prepared_v1/heldout.jsonl'))
    assert m['run']['train_sha256']==sha(Path('prepared_v1/train.jsonl'))
assert orig['run']['adapter_sha256'] is None and fine['run']['adapter_sha256']
assert {k:v for k,v in orig['run'].items() if k!='adapter_sha256'}=={k:v for k,v in fine['run'].items() if k!='adapter_sha256'},'Protocols differ'
a={x['row_id']:x for x in load_rows(args.original/'predictions.jsonl')};b={x['row_id']:x for x in load_rows(args.fine/'predictions.jsonl')}
assert len(a)==len(b)==862 and a.keys()==b.keys()
def correct(x):return x['exact_full_call'] if x['expected_route']=='call' else x['route_correct']
pair=collections.Counter((correct(a[k]),correct(b[k])) for k in a)
keys=['binary_call_accuracy','three_way_heuristic_route_accuracy','three_way_macro_f1','tool_name_accuracy_over_expected_call_rows','full_call_accuracy_over_expected_call_rows','full_call_accuracy_seen_tool','full_call_accuracy_unseen_positive_training_tool','argument_exact_value_rate_given_selected_tool','noncall_false_call_rate','parseable_available_schema_valid_rate_given_predicted_call','end_to_end_exact_call_or_correct_heuristic_noncall_route']
historic=json.loads(Path('experiments/historical_cpu/metrics.json').read_text())
out={'reference_historical_cpu_bfloat16':{k:historic[k] for k in keys},'paired_rows':862,'protocol':orig['run'],'paired_metrics':{k:{'original':orig[k],'fine_tuned':fine[k],'delta':fine[k]-orig[k]} for k in keys},'paired_end_to_end_changes':{'improved':pair[False,True],'regressed':pair[True,False],'both_correct':pair[True,True],'both_wrong':pair[False,False]},'generation_wall_s':{'original':orig['generation_wall_s_total'],'fine_tuned':fine['generation_wall_s_total']},'generated_tokens':{'original':orig['generated_tokens'],'fine_tuned':fine['generated_tokens']},'notes':'Original CPU BF16 baseline retained separately. Compare same-GPU same-dtype paired results; timings are synchronized batched throughput, not single-call latency. Exact call scoring and noncall heuristic labels unchanged.'}
args.out.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
