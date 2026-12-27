"""Evaluate generated FunctionGemma calls offline (never invoke tools).
Run with authorized access to Google's original checkpoint AFTER reviewing the
frozen manifest and preparing an environment with the listed dependencies.
"""
import argparse, collections, hashlib, json, re, time, math, platform, statistics
from pathlib import Path
from jsonschema import Draft202012Validator
from prepare_pref import NEG, ASK, canon
DEFAULT_MODEL='google/functiongemma-270m-it'
DEV_PROMPT=('You are a model that can do function calling with the following functions.\n'
            'If an applicable tool has all required inputs, call it. If required information is missing, ask for it. '
            'If the task cannot be completed with these tools, say so. Do not invent information or tools.')
START='<start_function_call>'; END='<end_function_call>'; ESC='<escape>'
class ParseError(ValueError): pass

# Strict data parser for Gemma native output. Does not evaluate code or execute functions.
class NativeParser:
    def __init__(self,s):self.s=s;self.i=0
    def ws(self):
        while self.i<len(self.s) and self.s[self.i].isspace():self.i+=1
    def eat(self,token):
        self.ws()
        if not self.s.startswith(token,self.i):raise ParseError('expected '+token)
        self.i+=len(token)
    def at(self,token):self.ws();return self.s.startswith(token,self.i)
    def key(self):
        self.ws()
        if self.at(ESC):return self.string()
        if self.at('"'):return self.json_string()
        m=re.match(r'[A-Za-z_][A-Za-z0-9_.-]*',self.s[self.i:])
        if not m:raise ParseError('invalid key')
        self.i+=len(m[0]);return m[0]
    def string(self):
        self.eat(ESC);k=self.s.find(ESC,self.i)
        if k<0:raise ParseError('unterminated escaped string')
        v=self.s[self.i:k];self.i=k+len(ESC);return v
    def json_string(self):
        self.ws()
        try:v,n=json.JSONDecoder().raw_decode(self.s[self.i:])
        except ValueError as e:raise ParseError('invalid JSON string') from e
        if not isinstance(v,str):raise ParseError('not string')
        self.i+=n;return v
    def obj(self):
        self.eat('{');out={}
        if self.at('}'):self.eat('}');return out
        while True:
            k=self.key();self.eat(':')
            if k in out:raise ParseError('duplicate key')
            out[k]=self.val()
            if self.at('}'):self.eat('}');return out
            self.eat(',')
    def array(self):
        self.eat('[');out=[]
        if self.at(']'):self.eat(']');return out
        while True:
            out.append(self.val())
            if self.at(']'):self.eat(']');return out
            self.eat(',')
    def val(self):
        self.ws()
        if self.at(ESC):return self.string()
        if self.at('"'):return self.json_string()
        if self.at('{'):return self.obj()
        if self.at('['):return self.array()
        m=re.match(r'(?:true|false|null|None|True|False|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)(?=\s*[,}\]])',self.s[self.i:])
        if not m:raise ParseError('invalid value')
        self.i+=len(m[0]);v=m[0]
        return {'None':None,'True':True,'False':False}.get(v,json.loads(v) if v not in ('None','True','False') else None)
    def parse(self):
        self.eat('call:');self.ws()
        n=re.match(r'[A-Za-z_][A-Za-z0-9_.-]*',self.s[self.i:])
        if not n:raise ParseError('invalid name')
        self.i+=len(n[0]);args=self.obj();self.ws()
        if self.i!=len(self.s):raise ParseError('trailing data')
        return {'name':n[0],'arguments':args}
def predicted(text):
    if START in text or END in text:
        spans=re.findall(re.escape(START)+r'(.*?)'+re.escape(END),text,re.S)
        if not spans or len(spans)!=text.count(START) or len(spans)!=text.count(END):
            return 'malformed_call',[]
        try:return 'call',[NativeParser(s.strip()).parse() for s in spans]
        except ParseError:return 'malformed_call',[]
    if 'call:' in text:return 'malformed_call',[]
    neg,ask=bool(NEG.search(text)),bool(ASK.search(text))
    if neg and not ask:return 'cannot',[]
    if ask and not neg:return 'clarify',[]
    return 'other_text',[]
def eq(a,b):return canon(a)==canon(b)
def score(row,text,latency=None):
    expected=row['target'];route,calls=predicted(text);actual_call=route in ('call','malformed_call')
    binary=(expected['decision']=='call')==actual_call
    same_route=route==expected['decision']
    exact_tool=expected['decision']=='call' and route=='call' and len(calls)==1 and calls[0]['name']==expected['tool']
    exact_args=bool(exact_tool and eq(calls[0]['arguments'],expected['arguments']))
    schemas={t['function']['name']:t['function']['parameters'] for t in row['tools']}
    valid=bool(calls and all(x['name'] in schemas and Draft202012Validator(schemas[x['name']]).is_valid(x['arguments']) for x in calls))
    # For correctly selected tools, match exact argument names and values, using union for extra/missing keys.
    keys=set(expected['arguments'] or {})
    matched=0;total=0
    if exact_tool:
        got=calls[0]['arguments'];all_keys=keys|set(got);total=len(all_keys)
        matched=sum(k in got and k in expected['arguments'] and eq(got[k],expected['arguments'][k]) for k in all_keys)
    return {'row_id':row['row_id'],'expected_route':expected['decision'],'expected_tool':expected['tool'],'predicted_route':route,'predicted_calls':calls,'binary_correct':binary,'route_correct':same_route,'exact_tool':bool(exact_tool),'exact_full_call':exact_args,'valid_available_call':valid,'arg_values_matched':matched,'arg_keys_union':total,'latency_s':latency,'raw_output':text}
def ratio(x,n):return x/n if n else None
def aggregate(items,train_names):
    n=len(items);calls=[x for x in items if x['expected_route']=='call'];non=[x for x in items if x['expected_route']!='call'];pred_calls=[x for x in items if x['predicted_route'] in ('call','malformed_call')];selected=[x for x in calls if x['exact_tool']]
    confusion=collections.defaultdict(collections.Counter)
    for x in items:confusion[x['expected_route']][x['predicted_route']]+=1
    f1={}
    for k in ('call','clarify','cannot'):
        tp=sum(x['expected_route']==k and x['predicted_route']==k for x in items);fp=sum(x['expected_route']!=k and x['predicted_route']==k for x in items);fn=sum(x['expected_route']==k and x['predicted_route']!=k for x in items)
        f1[k]=ratio(2*tp,2*tp+fp+fn)
    def percentile(a,p):
        if not a:return None
        a=sorted(a);return a[math.ceil(len(a)*p)-1]
    times=[x['latency_s'] for x in items if x['latency_s'] is not None]
    unseen=[x for x in calls if x['expected_tool'] not in train_names];seen=[x for x in calls if x['expected_tool'] in train_names]
    return {'rows':n,'binary_call_accuracy':ratio(sum(x['binary_correct'] for x in items),n),'three_way_heuristic_route_accuracy':ratio(sum(x['route_correct'] for x in items),n),'three_way_macro_f1':statistics.mean(v for v in f1.values() if v is not None),'per_route_f1':f1,'confusion':{k:dict(v) for k,v in confusion.items()},'tool_name_accuracy_over_expected_call_rows':ratio(sum(x['exact_tool'] for x in calls),len(calls)),'full_call_accuracy_over_expected_call_rows':ratio(sum(x['exact_full_call'] for x in calls),len(calls)),'full_call_accuracy_seen_tool':ratio(sum(x['exact_full_call'] for x in seen),len(seen)),'full_call_accuracy_unseen_positive_training_tool':ratio(sum(x['exact_full_call'] for x in unseen),len(unseen)),'seen_tool_call_rows':len(seen),'unseen_tool_call_rows':len(unseen),'argument_exact_value_rate_given_selected_tool':ratio(sum(x['arg_values_matched'] for x in selected),sum(x['arg_keys_union'] for x in selected)),'noncall_false_call_rate':ratio(sum(x['predicted_route'] in ('call','malformed_call') for x in non),len(non)),'parseable_available_schema_valid_rate_given_predicted_call':ratio(sum(x['valid_available_call'] for x in pred_calls),len(pred_calls)),'end_to_end_exact_call_or_correct_heuristic_noncall_route':ratio(sum(x['exact_full_call'] if x['expected_route']=='call' else x['route_correct'] for x in items),n),'latency_p50_s':percentile(times,.5),'latency_p95_s':percentile(times,.95),'notes':'Strict JSON argument equality, no semantic equivalence judgment or runtime tool execution. Noncall reference/prediction labels are heuristic; ambiguous model outputs count as other_text.'}
def load_rows(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('prepared_v1/heldout.jsonl'));p.add_argument('--train',type=Path,default=Path('prepared_v1/train.jsonl'));p.add_argument('--model',default=DEFAULT_MODEL);p.add_argument('--revision',required=True,help='Pin the authorized checkpoint commit hash.');p.add_argument('--output',type=Path,default=Path('baseline_results'));p.add_argument('--limit',type=int,default=None,help='Smoke-test only; omit for full baseline.');p.add_argument('--max-new-tokens',type=int,default=256);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');args=p.parse_args()
    import torch
    from transformers import AutoProcessor,AutoModelForCausalLM
    rows=load_rows(args.data);train_names={r['target']['tool'] for r in load_rows(args.train) if r['target']['decision']=='call'}
    if args.limit is not None:rows=rows[:args.limit]
    processor=AutoProcessor.from_pretrained(args.model,revision=args.revision)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,dtype=torch.float32 if args.device=='cpu' else torch.bfloat16).to(args.device).eval()
    args.output.mkdir(parents=True,exist_ok=True);scores=[]
    with (args.output/'predictions.jsonl').open('w') as f:
        for row in rows:
            messages=[{'role':'developer','content':DEV_PROMPT}]+row['messages']
            inputs=processor.apply_chat_template(messages,tools=row['tools'],add_generation_prompt=True,return_dict=True,return_tensors='pt').to(args.device)
            start=time.perf_counter()
            with torch.inference_mode():out=model.generate(**inputs,do_sample=False,max_new_tokens=args.max_new_tokens,pad_token_id=processor.tokenizer.eos_token_id if hasattr(processor,'tokenizer') else processor.eos_token_id)
            if args.device=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            text=processor.decode(out[0][inputs['input_ids'].shape[-1]:],skip_special_tokens=False)
            scored=score(row,text,elapsed);scores.append(scored);f.write(json.dumps(scored,ensure_ascii=False)+'\n');f.flush()
    metrics=aggregate(scores,train_names)
    metrics['run']={'model':args.model,'revision':args.revision,'heldout_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'train_sha256':hashlib.sha256(args.train.read_bytes()).hexdigest(),'device':args.device,'platform':platform.platform(),'torch':torch.__version__,'max_new_tokens':args.max_new_tokens,'do_sample':False,'developer_prompt':DEV_PROMPT,'limit':args.limit}
    (args.output/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
