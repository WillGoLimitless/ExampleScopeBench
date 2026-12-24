"""Load labeled inputs for aggregate reporting and protect package files."""
from __future__ import annotations
import json
from pathlib import Path


def read_jsonl(path):
    rows=[]
    for n,line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip(): continue
        try: row=json.loads(line)
        except ValueError as exc: raise ValueError(f'Invalid JSON at line {n}') from exc
        if not isinstance(row,dict): raise ValueError(f'Line {n} is not an object')
        rows.append(row)
    if not rows: raise ValueError('Input file is empty')
    return rows


def load_data(path):
    samples=[];seen=set()
    fields=('id','language','instruction','input_text','candidates','gold_items')
    for row in read_jsonl(path):
        if any(k not in row for k in fields):
            raise ValueError('Missing inference input field')
        sid=row['id']
        if not isinstance(sid,str) or not sid.strip() or sid in seen:
            raise ValueError('Duplicate or invalid input ID')
        seen.add(sid)
        if row['language'] not in ('en','zh'):
            raise ValueError('Unsupported input language: '+sid)
        if any(not isinstance(row[k],str) or not row[k].strip() for k in ('instruction','input_text')):
            raise ValueError('Invalid prompt text: '+sid)
        candidates=row['candidates']
        if (not isinstance(candidates,list) or not candidates
            or any(not isinstance(c,str) or not c.strip() for c in candidates)
            or len(set(candidates))!=len(candidates)):
            raise ValueError('Invalid candidate list: '+sid)
        if any(c not in row['input_text'] for c in candidates):
            raise ValueError('Candidate missing from input text: '+sid)
        gold=row['gold_items']
        if (not isinstance(gold,list)
            or any(not isinstance(x,str) or not x.strip() for x in gold)
            or len(set(gold))!=len(gold) or not set(gold)<=set(candidates)):
            raise ValueError('Invalid gold item list: '+sid)
        # run_inference passes an explicit input-only subset to build_prompt.
        samples.append({k:row[k] for k in fields})
    return samples


def guard_output(path,root):
    path=Path(path).resolve();root=Path(root).resolve()
    if path==root or root in path.parents:
        raise ValueError('Write run results outside the release package')
