"""Frozen FunctionGemma evaluator: paired original and LoRA, CPU or single CUDA.

Identical baseline prompt, parser, schema metric, length sort, native EOS, greedy
dynamic-cache decoding, max 256 generated tokens. Never execute a real tool.
"""
import argparse,hashlib,json,os,time,platform,shutil
from pathlib import Path
from baseline_eval import DEV_PROMPT,score,aggregate,load_rows

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def batches(entries,size):
    return [entries[i:i+size] for i in range(0,len(entries),size)]

def reconcile_record(record,groups):
    """Keep only contiguous complete batches, dropping crash-truncated tail."""
    if not record.exists():return [],0
    records=[];corrupt=False
    for line in record.read_text().splitlines():
        try:records.append(json.loads(line))
        except json.JSONDecodeError:corrupt=True;break
    good=[];offset=0
    for i,group in enumerate(groups):
        part=records[offset:offset+len(group)]
        expected=[r['row_id'] for _,r,_ in group]
        if len(part)!=len(group) or [x.get('row_id') for x in part]!=expected or any(x.get('batch_id')!=i for x in part):break
        good.extend(part);offset+=len(group)
    if corrupt or len(good)!=len(records):
        shutil.copy2(record,record.with_suffix('.interrupted-'+str(time.time_ns())+'.jsonl'))
        record.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in good))
    completed=0
    for g in groups:
        if len(g)<=len(good)-completed:completed+=len(g)
        else:break
    assert completed==len(good)
    nb=0;remaining=len(good)
    for g in groups:
        if len(g)>remaining:break
        remaining-=len(g);nb+=1
    return good,nb

def generate_active(model,ids,mask,eos_ids,max_new,torch,DynamicCache):
    size,plen=ids.shape;device=ids.device
    cache=DynamicCache(config=model.config)
    active=torch.arange(size,device=device);out=[[] for _ in range(size)]
    position_ids=(mask.long().cumsum(-1)-1).masked_fill(mask==0,1)
    with torch.inference_mode():
        res=model(input_ids=ids,attention_mask=mask,position_ids=position_ids,past_key_values=cache,use_cache=True,cache_position=torch.arange(plen,device=device),logits_to_keep=1,return_dict=True)
        for step in range(max_new):
            new=res.logits[:,-1,:].argmax(dim=-1)
            new_list=new.tolist()
            for i,tok in zip(active.tolist(),new_list):out[i].append(tok)
            if step==max_new-1:break
            keep=torch.tensor([i for i,x in enumerate(new_list) if x not in eos_ids],dtype=torch.long,device=device)
            if len(keep)==0:break
            if len(keep)!=len(active):cache.batch_select_indices(keep)
            active=active[keep];new=new[keep];mask=mask[keep]
            mask=torch.cat([mask,torch.ones((len(active),1),dtype=mask.dtype,device=device)],dim=-1)
            pos=(mask.long().sum(-1)-1).unsqueeze(-1)
            res=model(input_ids=new.unsqueeze(-1),attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True,cache_position=torch.tensor([plen+step],device=device),logits_to_keep=1,return_dict=True)
    return out

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--adapter',type=Path)
    p.add_argument('--data-dir',type=Path,default=Path('prepared_v1'))
    p.add_argument('--run-name',required=True)
    p.add_argument('--selection-file',type=Path,help='Required for heldout evaluation of the single selected candidate')
    p.add_argument('--split',choices=('dev','heldout'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--dtype',choices=('bfloat16','float32'),default='bfloat16')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--limit',type=int,help='Development split smoke only; no heldout smoke.')
    args=p.parse_args()
    assert args.batch_size>0 and args.threads>0
    if args.limit is not None:assert args.split=='dev' and args.limit>0
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,transformers,mlflow
    from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    device=torch.device(args.device)
    if device.type=='cuda':
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        if args.dtype=='bfloat16':assert torch.cuda.get_device_capability(0)[0]>=8, 'Select a native BF16-capable GPU'
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    manifest=json.loads((args.data_dir/'manifest.json').read_text())
    data=args.data_dir/(args.split+'.jsonl');train_path=args.data_dir/'train.jsonl'
    frozen=json.loads(Path('prepared_v1/manifest.json').read_text())
    assert digest(data)==frozen['files_sha256'][args.split+'.jsonl'],'Frozen evaluation data changed'
    assert digest(data)==manifest['files_sha256'][data.name]
    assert digest(train_path)==manifest['files_sha256'][train_path.name]
    rows=load_rows(data);assert len(rows)==manifest['splits'][args.split]['rows']
    if args.limit:rows=rows[:args.limit]
    train_names={r['target']['tool'] for r in load_rows(train_path) if r['target']['decision']=='call'}
    info=json.loads(Path('configs/functiongemma_checkpoint_manifest.json').read_text())
    for filename,h in info['sha256'].items():assert digest(args.model_dir/filename)==h,filename
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True);tokenizer.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=getattr(torch,args.dtype))
    model=model.to(device).eval()
    adapter_hash=None
    if args.adapter:
        from peft import PeftModel
        if args.split=='heldout':
            assert args.selection_file and args.selection_file.is_file()
            selected=json.loads(args.selection_file.read_text())
            assert Path(selected['adapter']).resolve()==args.adapter.resolve()
            assert selected['adapter_sha256']==digest(args.adapter/'adapter_model.safetensors')
            assert selected['train_sha256']==digest(train_path)
            assert selected['heldout_sha256']==digest(data)
        adapter_hash=digest(args.adapter/'adapter_model.safetensors')
        model=PeftModel.from_pretrained(model,args.adapter,local_files_only=True).merge_and_unload().to(device).eval()
    entries=[]
    for r in rows:
        prompt=tokenizer.apply_chat_template([{'role':'developer','content':DEV_PROMPT}]+r['messages'],tools=r['tools'],tokenize=False,add_generation_prompt=True)
        enc=tokenizer(prompt,add_special_tokens=False)['input_ids'];entries.append((len(enc),r,enc))
    entries.sort(key=lambda t:(t[0],t[1]['row_id']))
    groups=batches(entries,args.batch_size)
    args.out.mkdir(parents=True,exist_ok=True)
    run_info={'checkpoint':info['repo'],'adapter_sha256':adapter_hash,'split':args.split,'revision':info['revision'],'model_sha256':info['sha256']['model.safetensors'],'data_sha256':digest(data),'train_sha256':digest(train_path),'dtype':args.dtype,'device':args.device,'gpu_name':torch.cuda.get_device_name(0) if device.type=='cuda' else None,'cuda_runtime':torch.version.cuda,'threads':args.threads,'batch_size':args.batch_size,'max_new_tokens':256,'do_sample':False,'decoding':'active_batch_greedy_dynamic_cache','prompt':DEV_PROMPT,'sorting':'input token count, row_id','transformers':transformers.__version__,'torch':torch.__version__,'platform':platform.platform(),'limit':args.limit,'latency_note':'Total synchronized per-batch generation time (not model-load/tokenization or single-request latency).'}
    runfile=args.out/'run_info.json'
    if runfile.exists():assert json.loads(runfile.read_text())==run_info,'Evaluation config changed; use a new result directory'
    else:runfile.write_text(json.dumps(run_info,indent=2))
    record=args.out/'predictions.jsonl'
    results,next_batch=reconcile_record(record,groups)
    eos=model.generation_config.eos_token_id;eos_ids=set(eos if isinstance(eos,list) else [eos])
    pad=tokenizer.pad_token_id
    print('Running',len(rows),'rows starting batch',next_batch,'of',len(groups),flush=True)
    with record.open('a') as f:
        for bid,batch in enumerate(groups[next_batch:],start=next_batch):
            maxlen=max(x[0] for x in batch)
            ids=torch.tensor([[pad]*(maxlen-a)+b for a,r,b in batch],device=device)
            mask=torch.tensor([[0]*(maxlen-a)+[1]*a for a,r,b in batch],device=device)
            if device.type=='cuda':torch.cuda.synchronize()
            t=time.perf_counter()
            output=generate_active(model,ids,mask,eos_ids,256,torch,DynamicCache)
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-t;new_results=[]
            for (_,row,_),generated in zip(batch,output):
                for j,v in enumerate(generated):
                    if v in eos_ids:generated=generated[:j+1];break
                result=score(row,tokenizer.decode(generated,skip_special_tokens=False),None)
                result.update(generated_tokens=len(generated),truncated=len(generated)==256 and generated[-1] not in eos_ids,batch_s=elapsed,batch_size=len(batch),batch_id=bid)
                new_results.append(result)
            f.write(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in new_results));f.flush();os.fsync(f.fileno())
            results.extend(new_results)
            print(f'{len(results)}/{len(rows)} | batch {elapsed:.2f}s',flush=True)
            (args.out/'partial_metrics.json').write_text(json.dumps(aggregate(results,train_names),indent=2))
    assert len(results)==len(rows) and len({x['row_id'] for x in results})==len(rows)
    assert {x['row_id'] for x in results}=={x['row_id'] for x in rows}
    metrics=aggregate(results,train_names)
    times={x['batch_id']:x['batch_s'] for x in results};assert len(times)==len(groups)
    for key,val in times.items():assert all(x['batch_s']==val for x in results if x['batch_id']==key)
    metrics.update(run=run_info,generation_wall_s_total=sum(times.values()),generation_wall_s_this_run=sum(times.values()),generated_tokens=sum(x['generated_tokens'] for x in results),truncated_rows=sum(bool(x['truncated']) for x in results),parse_error_rows=sum(x['predicted_route']=='malformed_call' for x in results))
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    mlflow.set_tracking_uri(Path('mlruns').resolve().as_uri());mlflow.set_experiment('FunctionGemma-When2Call')
    name=args.run_name+'-'+args.split+'-'+args.device+'-'+args.dtype+('-smoke' if args.limit else '')
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({k:str(v) for k,v in run_info.items()});mlflow.log_metrics({k:v for k,v in metrics.items() if type(v) in (float,int)})
        for filename in ('run_info.json','metrics.json','predictions.jsonl'):mlflow.log_artifact(str(args.out/filename),artifact_path=args.split)
        (args.out/'mlflow_run_id.txt').write_text(run.info.run_id)
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':run()
