"""Train a FunctionGemma LoRA adapter offline. Only clean v1 TRAIN rows update weights.

Uses official FunctionGemma chat template, assistant-only next-token loss, and
computes output logits only for supervised positions rather than every prompt token.
No tools execute. The frozen holdout is never read by this training process.
"""
import argparse, hashlib, itertools, json, math, os, random, time, statistics, re, shutil
from pathlib import Path
from baseline_eval import DEV_PROMPT, predicted, load_rows

DATA=Path('prepared_v1')
CONFIG=Path('configs/experiment_v1.json')

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verified_rows(which):
    manifest=json.loads((DATA/'manifest.json').read_text())
    f=DATA/(which+'.jsonl')
    assert sha(f)==manifest['files_sha256'][f.name], f'Frozen {which} hash mismatch'
    rows=load_rows(f)
    assert len(rows)==manifest['splits'][which]['rows']
    return rows

def verify_model(root):
    m=json.loads(Path('configs/functiongemma_checkpoint_manifest.json').read_text())
    for k,h in m['sha256'].items():
        assert sha(root/k)==h, f'Checkpoint file hash mismatch: {k}'
    return m

def native_value(v):
    # Official Jinja emits unquoted nested keys (e.g. $lt). The frozen
    # evaluation parser accepts escaped/JSON-quoted keys. Use quotes only
    # on non-identifier keys, preserving every argument and value.
    if isinstance(v,dict):
        return '{'+','.join((k if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]*',k) else json.dumps(k,ensure_ascii=False))+':'+native_value(x) for k,x in sorted(v.items()))+'}'
    if isinstance(v,list):return '['+','.join(native_value(x) for x in v)+']'
    if isinstance(v,str):
        assert '<escape>' not in v
        return '<escape>'+v+'<escape>'
    return json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def encode(row,tok):
    prefix=[{'role':'developer','content':DEV_PROMPT}]+row['messages']
    target=row['target']
    if target['decision']=='call':
        answer={'role':'assistant','content':'','tool_calls':[{
            'type':'function','function':{'name':target['tool'],'arguments':target['arguments']}}]}
    else:
        answer={'role':'assistant','content':target['assistant_text']}
    p=tok.apply_chat_template(prefix,tools=row['tools'],tokenize=False,add_generation_prompt=True)
    t=tok.apply_chat_template(prefix+[answer],tools=row['tools'],tokenize=False,add_generation_prompt=False)
    assert t.startswith(p),f'Prompt is not text prefix for row {row["row_id"]}'
    if target['decision']=='call':
        route,calls=predicted(t[len(p):])
        if route!='call':
            t=p+'<start_function_call>call:'+target['tool']+native_value(target['arguments'])+'<end_function_call><start_function_response>'
    p_ids=tok(p,add_special_tokens=False)['input_ids']
    t_ids=tok(t,add_special_tokens=False)['input_ids']
    assert t_ids[:len(p_ids)]==p_ids,f'Token prefix mismatch row {row["row_id"]}'
    assert len(t_ids)>len(p_ids)
    # The baseline generation config ends on one of these three native EOS IDs.
    eos_ids={1,50,106}
    stop=next((j for j in range(len(p_ids),len(t_ids)) if t_ids[j] in eos_ids),None)
    assert stop is not None, f'No native completion stop for row {row["row_id"]}'
    t_ids=t_ids[:stop+1]
    if target['decision']=='call':
        route,calls=predicted(t[len(p):])
        assert route=='call' and len(calls)==1,calls
        assert calls[0]['name']==target['tool'] and calls[0]['arguments']==target['arguments'], row['row_id']
    return (row['row_id'],t_ids,len(p_ids))

def batches(entries,bs,seed):
    # Bucket lengths within randomized windows; no split crossing.
    rng=random.Random(seed); order=list(entries);rng.shuffle(order)
    blocks=[]
    for i in range(0,len(order),bs*48):
        window=sorted(order[i:i+bs*48],key=lambda x:len(x[1]))
        blocks.extend(window[j:j+bs] for j in range(0,len(window),bs))
    rng.shuffle(blocks)
    return blocks

def collate(batch,tok,torch):
    length=max(len(x[1]) for x in batch);ids=[];masks=[];labels=[]
    for _,seq,p in batch:
        pad=length-len(seq)
        ids.append(seq+[tok.pad_token_id]*pad)
        masks.append([1]*len(seq)+[0]*pad)
        labels.append([-100]*p+seq[p:]+[-100]*pad)
    return (torch.tensor(ids),torch.tensor(masks),torch.tensor(labels))

def masked_loss(model,ids,mask,labels,torch,sample_weights=None):
    lm=model.get_base_model()
    transform=lm.model
    result=transform(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True)
    hidden=result.last_hidden_state[:,:-1,:]
    wanted=labels[:,1:]!=-100
    states=hidden[wanted]
    targets=labels[:,1:][wanted]
    logits=lm.lm_head(states)
    cap=getattr(lm.config,'final_logit_softcapping',None)
    if cap:logits=torch.tanh(logits/cap)*cap
    if sample_weights is None:
        loss=torch.nn.functional.cross_entropy(logits.float(),targets,reduction='sum')
    else:
        wt=sample_weights[:,None].expand_as(wanted)[wanted]
        loss=(torch.nn.functional.cross_entropy(logits.float(),targets,reduction='none')*wt).sum()
    return loss,len(targets)

def persist(model,opt,scheduler,root,step,config,torch,run_id,device):
    root.mkdir(exist_ok=True,parents=True)
    temp=root/f'.step-{step:05d}.tmp'
    dest=root/f'step-{step:05d}'
    if dest.exists():raise RuntimeError(f'Checkpoint already exists: {dest}')
    model.save_pretrained(temp)
    torch.save({'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
                'step':step,'torch_rng':torch.get_rng_state().cpu(),'python_rng':random.getstate(),
                'cuda_rng':[x.cpu() for x in torch.cuda.get_rng_state_all()] if device.type=='cuda' else None,
                'training_device':str(device),'torch_version':torch.__version__,
                'config_sha256':sha(CONFIG)},temp/'optimizer_state.pt')
    import mlflow
    experiment=mlflow.get_run(run_id).info.experiment_id
    run_store=Path('mlruns')/experiment/run_id
    shutil.copytree(run_store,temp/'mlflow_snapshot')
    temp.rename(dest)
    return dest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,default=Path('prepared_v1'))
    p.add_argument('--run-name',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--chunk-steps',type=int,default=0,help='Train up to this many optimizer steps, save an exact resumable checkpoint, then exit.')
    p.add_argument('--resume',type=Path)
    p.add_argument('--activation-checkpointing',action='store_true')
    p.add_argument('--checkpoint-interval',type=int,default=25)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=p.parse_args()
    global CONFIG,DATA
    CONFIG=args.config; DATA=args.data_dir
    assert not(args.smoke_steps and args.chunk_steps), 'Smoke and resumable training chunks are distinct.'
    assert not(args.smoke_steps and args.resume), 'A smoke run is not a continuation of full training.'
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch,mlflow,transformers,peft
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import get_peft_model,LoraConfig,PeftModel
    c=json.loads(CONFIG.read_text()); modelinfo=verify_model(args.model_dir)
    torch.set_num_threads(c['threads']);torch.set_num_interop_threads(1)
    random.seed(c['seed']);torch.manual_seed(c['seed'])
    device=torch.device(args.device)
    if device.type=='cuda':
        assert torch.cuda.is_available(), 'CUDA device not available'
        assert torch.cuda.device_count()==1, 'Single-GPU experiment; set CUDA_VISIBLE_DEVICES to one device'
        assert c['model_dtype']=='float32', 'Original resumed v1 uses FP32 training'
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        torch.use_deterministic_algorithms(True,warn_only=True)
        torch.cuda.manual_seed_all(c['seed'])
    args.out.mkdir(exist_ok=True,parents=True)
    token=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    rows=verified_rows('train')
    call_weight=float(c.get('call_weight',1)); assert 1 <= call_weight <= 3
    weights={r['row_id']:call_weight if r['target']['decision']=='call' else 1.0 for r in rows}
    entries=[encode(r,token) for r in rows]
    lens=[len(e[1]) for e in entries]
    prep={'examples':len(entries),'all_tokens':sum(lens),'max_tokens':max(lens),
          'median_tokens':statistics.median(lens),'supervised_tokens':sum(len(e[1])-e[2] for e in entries)}
    (args.out/'tokenization.json').write_text(json.dumps(prep,indent=2)); print(prep,flush=True)
    lm=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=getattr(torch,c["model_dtype"]))
    lm.config.use_cache=False
    if args.resume:model=PeftModel.from_pretrained(lm,args.resume,is_trainable=True)
    else:model=get_peft_model(lm,LoraConfig(task_type='CAUSAL_LM',r=c['rank'],lora_alpha=c['lora_alpha'],lora_dropout=c['lora_dropout'],target_modules=c['target_modules'],bias='none'))
    if args.activation_checkpointing:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        lm.enable_input_require_grads()
    model=model.to(device)
    model.train()
    model.print_trainable_parameters()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=c['learning_rate'],weight_decay=c['weight_decay'],foreach=False,fused=False)
    groups=[]
    for epoch in range(c['epochs']):
        micro=batches(entries,c['micro_batch_size'],c['seed']+epoch)
        groups.extend(micro[i:i+c['gradient_accumulation_steps']] for i in range(0,len(micro),c['gradient_accumulation_steps']))
    steps_per_epoch=math.ceil(math.ceil(len(entries)/c['micro_batch_size'])/c['gradient_accumulation_steps'])
    assert len(groups)==c['epochs']*steps_per_epoch
    steps=len(groups)
    warmup=max(1,int(steps*c['warmup_fraction']))
    def multiplier(step):
        if step<warmup:return (step+1)/warmup
        return max(0,(steps-step)/(steps-warmup))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,multiplier)
    first=0;examples_seen=0; rng_note='fresh seed'; transition_seed=None
    if args.resume:
        state=torch.load(args.resume/'optimizer_state.pt',map_location='cpu',weights_only=False)
        assert state['config_sha256']==sha(CONFIG)
        opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        for group in opt.param_groups:
            group['foreach']=False;group['fused']=False;group['capturable']=False
        first=state['step'];torch.set_rng_state(state['torch_rng'].cpu());random.setstate(state['python_rng'])
        # Optimizer load_state_dict maps Adam moments to active parameter device.
        for param,slot in opt.state.items():
            for k,v in slot.items():
                if torch.is_tensor(v):
                    wanted_device=torch.device('cpu') if k=='step' else param.device
                    if v.device!=wanted_device:slot[k]=v.to(wanted_device)
        if device.type=='cuda':
            if state.get('cuda_rng') is not None:
                assert len(state['cuda_rng'])==torch.cuda.device_count()
                torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']]);rng_note='exact CUDA RNG restored'
            else:
                transition_seed=int.from_bytes(hashlib.sha256(f"{c['seed']}:cpu-to-cuda:{first}".encode()).digest()[:8],'big')%(2**63-1)
                torch.cuda.manual_seed_all(transition_seed)
                rng_note='CPU RNG restored exactly; CUDA dropout RNG seeded deterministically for first CUDA step; not bit-identical to CPU continuation'
        else:rng_note='CPU RNG restored exactly'
        assert all(int(slot['step'].item())==first for slot in opt.state.values())
        examples_seen=sum(len(b) for g in groups[:first] for b in g)
    limit=args.smoke_steps or args.chunk_steps
    end=min(steps,first+limit) if limit else steps
    if first>=steps:raise RuntimeError('Already completed the planned training')
    if args.resume:
        log_path=args.out/'training_log.jsonl'
        assert log_path.exists()
        log_entries=[json.loads(x) for x in log_path.read_text().splitlines() if x.strip()]
        committed=[x for x in log_entries if x['step']<=first]
        assert [x['step'] for x in committed]==list(range(1,first+1))
        log_path.write_text(''.join(json.dumps(x)+'\n' for x in committed))
    elif (args.out/'training_log.jsonl').exists():
        raise RuntimeError('Existing progress: resume from a saved checkpoint instead of overwriting')
    mlflow.set_tracking_uri(Path('mlruns').resolve().as_uri())
    mlflow.set_experiment('FunctionGemma-When2Call')
    runname=args.run_name
    run_args={'run_name':runname}
    runfile=args.out/'run_id.txt'
    if args.resume:
        assert runfile.exists()
        run_args={'run_id':runfile.read_text().strip()}
    with mlflow.start_run(**run_args) as run:
        runtime={'resume_after_step':first,'device':str(device),'gpu_name':torch.cuda.get_device_name(0) if device.type=='cuda' else None,'torch_version':torch.__version__,'cuda_runtime':torch.version.cuda,'dtype':c['model_dtype'],'tf32':False if device.type=='cuda' else None,'activation_checkpointing':args.activation_checkpointing,'rng_note':rng_note,'transition_seed':transition_seed,'adamw_foreach':False,'adamw_fused':False,'config_sha256':sha(CONFIG)}
        runtime_file=args.out/f'runtime_segment_after_{first:05d}_{time.time_ns()}.json'
        runtime_file.write_text(json.dumps(runtime,indent=2))
        mlflow.set_tags({'activation_checkpointing':str(args.activation_checkpointing),'checkpoint_interval':str(args.checkpoint_interval),'last_device':str(device),'last_torch_version':torch.__version__,'last_cuda_runtime':str(torch.version.cuda),'last_rng_note':rng_note})
        mlflow.log_artifact(str(runtime_file),artifact_path='runtime_segments')
        mlflow.log_params({**{k:str(v) for k,v in c.items()},'model_revision':modelinfo['revision'],'weights_sha256':modelinfo['sha256']['model.safetensors'],'train_sha256':sha(DATA/'train.jsonl'),'total_optimizer_steps':steps,'smoke_steps':args.smoke_steps,'torch_version':mlflow.get_run(run.info.run_id).data.params.get('torch_version',torch.__version__),'transformers_version':transformers.__version__,'peft_version':peft.__version__})
        mlflow.log_artifact(str(CONFIG));mlflow.log_artifact(str(DATA/'manifest.json'));mlflow.log_artifact(str(args.out/'tokenization.json'))
        (args.out/'run_id.txt').write_text(run.info.run_id)
        times=[];start=time.perf_counter()
        with (args.out/'training_log.jsonl').open('a') as log:
            for i,group in enumerate(groups[first:end],start=first):
                
                if device.type=='cuda':torch.cuda.synchronize()
                tick=time.perf_counter();opt.zero_grad(set_to_none=True)
                total_token=sum((len(e[1])-e[2])*weights[e[0]] for b in group for e in b)
                sum_l=0.
                for b in group:
                    ids,mask,labels=(t.to(device) for t in collate(b,token,torch))
                    sample_weights=torch.tensor([weights[e[0]] for e in b],device=device,dtype=torch.float32) if call_weight != 1 else None
                    loss,n=masked_loss(model,ids,mask,labels,torch,sample_weights)
                    assert n==sum(len(e[1])-e[2] for e in b)
                    (loss/total_token).backward()
                    sum_l+=float(loss.detach());examples_seen+=len(b)
                grad_norm=float(torch.nn.utils.clip_grad_norm_(params,c['max_grad_norm']))
                if not math.isfinite(grad_norm):raise FloatingPointError('nonfinite gradient')
                opt.step();scheduler.step()
                if device.type=='cuda':torch.cuda.synchronize()
                elapsed=time.perf_counter()-tick;times.append(elapsed)
                rec={'step':i+1,'loss':sum_l/total_token,'grad_norm':grad_norm,'lr':opt.param_groups[0]['lr'],'step_s':elapsed,'examples_seen':examples_seen}
                log.write(json.dumps(rec)+'\n');log.flush();print(json.dumps(rec),flush=True)
                mlflow.log_metrics({k:v for k,v in rec.items() if k!='step'},step=i+1)
                if (i+1)%args.checkpoint_interval==0 or i+1==end or (i+1)%steps_per_epoch==0:
                    print('saved',persist(model,opt,scheduler,args.out,i+1,c,torch,run.info.run_id,device),flush=True)
        rec={'steps_completed':end,'planned_steps':steps,'examples_seen':examples_seen,
             'median_optimizer_step_s':statistics.median(times),'elapsed_s':time.perf_counter()-start,
             'estimated_full_epoch_hours':statistics.median(times)*steps/3600,'smoke':bool(args.smoke_steps),'full_epoch_complete':end==steps and not bool(args.smoke_steps),'remaining_optimizer_steps':steps-end,'steps_per_epoch':steps_per_epoch,'completed_epochs':end//steps_per_epoch,'device':str(device),'training_dtype':c['model_dtype']}
        (args.out/'training_summary.json').write_text(json.dumps(rec,indent=2))
        mlflow.log_metrics({k:v for k,v in rec.items() if type(v) in (float,int)})
        mlflow.log_artifact(str(args.out/'training_log.jsonl'));mlflow.log_artifact(str(args.out/'training_summary.json'))
        print(rec,flush=True)
if __name__=='__main__':main()
