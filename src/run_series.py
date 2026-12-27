"""Sequential, dev-selected controlled experiments with hard runtime guard. Provider stopAt must also be set."""
import sys,os,json,time,hashlib,subprocess,signal,fcntl,shutil,math
from pathlib import Path
root=Path.cwd(); OUT=Path('runs/v2_series');OUT.mkdir(parents=True,exist_ok=True)
code=Path('src')
lock=open(OUT/'series.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
deadline=float(sys.argv[1])
assert deadline>time.time()+120
base=Path(sys.argv[2])
assert base.is_dir()
def atomic(path,data):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(data,indent=2));p.replace(path)
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def status(stage,**kw):
    atomic(OUT/'status.json',{'stage':stage,'time':time.time(),'deadline':deadline,**kw})
def call(name,args):
    left=int(deadline-time.time())-90
    if left<120:raise TimeoutError('budget time guard')
    status(name,remaining_s=left)
    with (OUT/(name+'.log')).open('w') as f:
        child=subprocess.Popen([sys.executable,*map(str,args)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while child.poll() is None:
                if time.time() >= deadline-90:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
                    raise TimeoutError('budget time guard')
                time.sleep(5)
            if child.returncode:raise RuntimeError(f'{name} exit {child.returncode}')
        finally:
            if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
orig=json.loads(Path('configs/experiment_v1.json').read_text())
# Preserve original FP32, LoRA, seed, batch, token loss and schedules; use only
# dev for candidate comparison. v1 archived paired dev is contextual control,
# repeat pure-CUDA original settings for a same-hardware experiment control.
configs={}
def config(name,weight=1,lr=1e-4,epochs=1,dataset='prepared_v1'):
    c={**orig,'epochs':epochs,'learning_rate':lr,'call_weight':weight,'selection_rule':'dev-only comparison; holdout frozen until selection'}
    d=OUT/name;d.mkdir(exist_ok=True)
    cf=d/'config.json';atomic(cf,c);configs[name]=(c,cf,dataset)
    return name
def train(name,weight=1,lr=1e-4,epochs=1,dataset='prepared_v1'):
    config(name,weight,lr,epochs,dataset)
    c,cf,ds=configs[name]
    tr=OUT/name/'train'
    call(name+'-train',[code/'train_experiment.py','--model-dir',base,'--config',cf,'--data-dir',ds,'--out',tr,'--run-name',name,'--device','cuda','--activation-checkpointing','--checkpoint-interval','100'])
    summary=json.loads((tr/'training_summary.json').read_text())
    assert summary['full_epoch_complete'] and summary['completed_epochs']==epochs
    assert summary['examples_seen']==json.loads((Path(ds)/'manifest.json').read_text())['splits']['train']['rows']*epochs
    return [tr/f'step-{summary["steps_per_epoch"]*i:05d}' for i in range(1,epochs+1)]
def assess(name,adapter,ds,config,epochs):
    d=OUT/'dev'/name
    call(name+'-dev',[code/'eval_experiment.py','--model-dir',base,'--adapter',adapter,'--split','dev','--data-dir',ds,'--out',d,'--run-name',name,'--device','cuda','--dtype','bfloat16','--batch-size','32'])
    m=json.loads((d/'metrics.json').read_text());assert m['rows']==851
    return {'name':name,'adapter':str(adapter),'adapter_sha256':hashfile(adapter/'adapter_model.safetensors'),'dataset':ds,'config':config,'epochs':epochs,'metrics':m}
def rank(d):
    m=d['metrics'];return (m['end_to_end_exact_call_or_correct_heuristic_noncall_route'],m['full_call_accuracy_over_expected_call_rows'],m['tool_name_accuracy_over_expected_call_rows'],-m['noncall_false_call_rate'])
def select(results,v1):
    # Predeclared guardrail: limit unnecessary calls to no more than 3 pp above v1 dev;
    # maximize exact end-to-end score, then exact call, then name accuracy. V1 is eligible fallback.
    eligible=[x for x in results if x['metrics']['noncall_false_call_rate']<=v1['metrics']['noncall_false_call_rate']+.03]
    return max(eligible,key=rank)
def compact(r):
    return {k:r['metrics'][k] for k in ('rows','end_to_end_exact_call_or_correct_heuristic_noncall_route','binary_call_accuracy','three_way_heuristic_route_accuracy','tool_name_accuracy_over_expected_call_rows','full_call_accuracy_over_expected_call_rows','noncall_false_call_rate','parse_error_rows')}
try:
    # Existing v1 development evaluation was saved after completing full training.
    v1a=Path('runs/v1_train/step-00437')
    v1m=json.loads(Path('runs/v1_dev_paired/metrics.json').read_text())
    assert v1m['run']['adapter_sha256']==hashfile(v1a/'adapter_model.safetensors') and v1m['rows']==851
    v1={'name':'original-v1','adapter':str(v1a),'adapter_sha256':hashfile(v1a/'adapter_model.safetensors'),'dataset':'prepared_v1','config':orig,'epochs':1,'metrics':v1m}
    results=[v1]
    atomic(OUT/'results.json',results)
    # Control reproduces v1 config from scratch in a single GPU environment.
    a=train('control-gpu');results.append(assess('control-gpu',a[0],'prepared_v1',configs['control-gpu'][0],1));atomic(OUT/'results.json',results)
    a=train('weighted',weight=1.75);results.append(assess('weighted',a[0],'prepared_v1',configs['weighted'][0],1));atomic(OUT/'results.json',results)
    # Lower LR with two-epoch schedule; judge both checkpoints on dev.
    a=train('lower-lr-two-epochs',weight=1.75,lr=5e-5,epochs=2)
    for i,x in enumerate(a,1):
        results.append(assess('lower-lr-epoch-'+str(i),x,'prepared_v1',configs['lower-lr-two-epochs'][0],i));atomic(OUT/'results.json',results)
    best=max([x for x in results[1:] if x['metrics']['noncall_false_call_rate']<=v1['metrics']['noncall_false_call_rate']+.03] or [results[1]],key=rank)
    atomic(OUT/'pre_repair_choice.json',{'selected':best['name'],'config':best['config'],'epochs':best['epochs'],'metrics':compact(best)})
    # Use the best clean configuration for a matched repair ablation. If the one-epoch
    # checkpoint is from a two-epoch schedule, train repaired under same two-epoch schedule,
    # but compare at the corresponding same epoch, not the final epoch automatically.
    c=best['config'];a=train('repaired',weight=c.get('call_weight',1),lr=c['learning_rate'],epochs=c['epochs'],dataset='prepared_v2')
    repaired=assess('repaired-matched-epoch-'+str(best['epochs']),a[best['epochs']-1],'prepared_v2',configs['repaired'][0],best['epochs']);results.append(repaired)
    atomic(OUT/'results.json',results)
    chosen=select(results,v1)
    selection={'name':chosen['name'],'adapter':chosen['adapter'],'adapter_sha256':chosen['adapter_sha256'],'dataset':chosen['dataset'],'train_sha256':hashfile(Path(chosen['dataset'])/'train.jsonl'),'heldout_sha256':hashfile(Path('prepared_v1/heldout.jsonl')),'dev_sha256':hashfile(Path('prepared_v1/dev.jsonl')),'rule':'maximize dev end-to-end with <= v1 + 3pp false calls; ties exact calls then tool name','metrics':compact(chosen),'dev_candidates':[{'name':x['name'],**compact(x)} for x in results]}
    atomic(OUT/'selection.json',selection)
    if chosen['name']=='original-v1':
        shutil.copytree('runs/v1_heldout_paired',OUT/'selected_heldout')
    else:
        call('selected-heldout',[code/'eval_experiment.py','--model-dir',base,'--adapter',chosen['adapter'],'--split','heldout','--data-dir',chosen['dataset'],'--out',OUT/'selected_heldout','--run-name','selected-'+chosen['name'],'--selection-file',OUT/'selection.json','--device','cuda','--dtype','bfloat16','--batch-size','32'])
    hm=json.loads((OUT/'selected_heldout/metrics.json').read_text());assert hm['rows']==862
    status('COMPLETE',selected=chosen['name'],heldout_metrics=hm)
except Exception as exc:
    status('FAILED',error=repr(exc))
    raise
