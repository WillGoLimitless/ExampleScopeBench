"""Run model inference and report aggregate EM and F1 on ExampleScopeBench."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

from examplescope.prompts import build_prompt
from examplescope.data_io import load_data, guard_output

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def response_metrics(text, gold):
    """Score one response in memory; extra names remain false positives."""
    if not isinstance(text,str):
        raise ValueError('Backend must return a text response')
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):
        lines=text.splitlines()
        text='\n'.join(lines[1:-1]).strip()
    try:
        payload=json.loads(text)
    except ValueError:
        # Also accept a JSON object surrounded by explanatory text.
        match=re.search(r'\{.*\}',text,flags=re.S)
        try:payload=json.loads(match.group()) if match else None
        except ValueError:payload=None
    items=payload.get('selected_items') if isinstance(payload,dict) else payload
    if not isinstance(items,list) or any(not isinstance(x,str) or not x.strip() for x in items):
        return 0,0.0
    predicted={x.strip() for x in items}
    expected=set(gold)
    exact=int(predicted==expected)
    denominator=len(predicted)+len(expected)
    return exact,2*len(predicted & expected)/denominator if denominator else 1.0


def load_progress(path, fingerprint, n_samples):
    if not path.exists():
        return dict(fingerprint=fingerprint,completed=0,exact_match_sum=0,f1_sum=0.0)
    progress=json.loads(path.read_text(encoding='utf-8'))
    n=progress.get('completed');em=progress.get('exact_match_sum');f1=progress.get('f1_sum')
    if (progress.get('fingerprint')!=fingerprint
        or type(n) is not int or not 0<=n<=n_samples
        or type(em) is not int or not 0<=em<=n
        or type(f1) not in (int,float) or not math.isfinite(f1)
        or not em-1e-8<=f1<=n+1e-8):
        raise ValueError('Invalid aggregate checkpoint or mismatched run settings')
    return progress


class APIBackend:
    def __init__(self, args):
        from openai import OpenAI
        key = os.environ.get('OPENAI_API_KEY')
        if not key:
            raise ValueError('Set OPENAI_API_KEY in your environment before using the API backend.')
        self.args = args
        self.client = OpenAI(api_key=key, base_url=args.base_url, timeout=args.timeout, max_retries=3)

    def generate(self, prompt):
        r = self.client.chat.completions.create(
            model=self.args.model, messages=[{'role':'user','content':prompt}],
            temperature=0, max_tokens=self.args.max_tokens,
        )
        if not r.choices:
            raise RuntimeError('API returned no choices; this sample was not counted.')
        content = r.choices[0].message.content
        if content is not None and not isinstance(content, str):
            raise RuntimeError('API returned unsupported non-text content; this sample was not counted.')
        return {'raw_response':content or '',
                'truncated':r.choices[0].finish_reason=='length',
                'finish_reason':r.choices[0].finish_reason}


def run(args):
    data = Path(args.data).resolve()
    samples = load_data(data)
    # Only task inputs reach the model. Labels and metadata are never passed.
    prompts = [build_prompt({k:s[k] for k in ['language','instruction','input_text','candidates']}) for s in samples]
    config = dict(model=args.model,backend=args.backend,temperature=0,max_tokens=args.max_tokens,
                  data_sha256=digest(data),prompt_sha256=digest(SCRIPTS/'examplescope/prompts.py'),
                  implementation_sha256=hashlib.sha256(b''.join((SCRIPTS/p).read_bytes() for p in ['run_inference.py','examplescope/local_backend.py','examplescope/data_io.py'])).hexdigest(),
                  disable_thinking=args.disable_thinking,device=args.device,dtype=args.dtype,
                  base_url=args.base_url if args.backend=='api' else None,
                  trust_remote_code=args.trust_remote_code)
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    name = re.sub(r'[^a-zA-Z0-9._-]+','_',args.model.rstrip('/\\').replace('\\','/').split('/')[-1]) or 'model'
    out = Path(args.output).resolve() if args.output else ROOT.parent/'ExampleScopeBench_results'/(name+'_'+fingerprint[:8])
    guard_output(out, ROOT)
    if data==out or out in data.parents:
        raise ValueError('Output directory must not contain the input dataset')
    out.mkdir(parents=True,exist_ok=True)
    lock = out/'.run.lock'
    try:
        fd=os.open(str(lock), os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Run directory is locked. If a previous process stopped, remove .run.lock only after confirming it is no longer running.')
    os.close(fd)
    backend=None
    try:
        manifest = out/'run_manifest.json'
        checkpoint = out/'.progress.json'
        if (checkpoint.exists() or (out/'metrics.json').exists()) and not manifest.exists():
            raise ValueError('Checkpoint has no run manifest; use a distinct output directory')
        if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))['fingerprint']!=fingerprint:
            raise ValueError('Run settings changed. Choose a different --output directory.')
        atomic_json(manifest,dict(fingerprint=fingerprint,configuration=config,n_samples=len(samples)))
        progress=load_progress(checkpoint,fingerprint,len(samples))
        print(f'Model: {args.model}\nOutput: {out}\nCompleted: {progress["completed"]}/{len(samples)}',flush=True)
        if progress['completed']<len(samples):
            if args.backend=='api': backend=APIBackend(args)
            else:
                from examplescope.local_backend import LocalHFRunner
                backend=LocalHFRunner(args.model,args.device,args.dtype,args.max_tokens,0,args.trust_remote_code,args.disable_thinking)
        for i,(s,prompt) in enumerate(zip(samples,prompts),1):
            if i<=progress['completed']: continue
            result = backend.generate(prompt)
            if isinstance(result,str):
                result={'raw_response':result,'truncated':False}
            exact,f1=response_metrics(result['raw_response'],s['gold_items'])
            progress['completed']=i
            progress['exact_match_sum']+=exact
            progress['f1_sum']+=f1
            # Only aggregate totals are persisted, never model answers.
            atomic_json(checkpoint,progress)
            if i%10==0 or i==len(samples): print(f'Completed: {i}/{len(samples)}',flush=True)
        metrics=dict(n=len(samples),exact_match=progress['exact_match_sum']/len(samples),f1=progress['f1_sum']/len(samples))
        atomic_json(out/'metrics.json',metrics)
        print(json.dumps(metrics,ensure_ascii=False,indent=2))
        print('Saved metrics: '+str(out/'metrics.json'))
        return out
    finally:
        try:
            if backend and hasattr(backend,'client'): backend.client.close()
        finally:
            lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['local','api'],required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--data',default=str(ROOT/'data/examplescope.jsonl'))
    parser.add_argument('--output',default=None)
    parser.add_argument('--max-tokens',type=int,default=256)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--dtype',choices=['auto','fp16','bf16','fp32'],default='auto')
    parser.add_argument('--disable-thinking',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--trust-remote-code',action='store_true')
    parser.add_argument('--base-url',default=os.environ.get('OPENAI_BASE_URL','https://api.openai.com/v1'))
    parser.add_argument('--timeout',type=float,default=180)
    args=parser.parse_args()
    if args.max_tokens<1 or args.timeout<=0: parser.error('Token limit and timeout must be positive')
    try: run(args)
    except (Exception,KeyboardInterrupt) as exc:
        # Never print provider messages that could include credentials or headers.
        if type(exc).__module__.startswith('openai'):
            print('API request failed: '+type(exc).__name__+'. Aggregate progress is saved; rerun the same command to resume.')
        else: print(f'ERROR: {exc}')
        raise SystemExit(1)


if __name__=='__main__': main()
