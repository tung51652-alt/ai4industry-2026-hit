import json,difflib,re
from pathlib import Path
exec(Path(__file__).with_name('score2.py').read_text().split('X=')[0])
R={}
for l in open(S+'mm_vong2.jsonl'): k,v=json.loads(l); R[k]=v
def errs(a,b):  # positions in gold a that are wrong in b
    s=set()
    for t,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        if t!='equal': s|=set(range(i,max(j,i+1)))
    return s
for x,y in(('Qwen3-VL-4B@300','PaddleOCR-VL@300'),('Qwen3-VL-4B@200','PaddleOCR-VL@200')):
    if x not in R or y not in R: continue
    ea=eb=both=0
    for g in G:
        a=n(G[g]); A,B=errs(a,n(R[x][g]['text'])),errs(a,n(R[y][g]['text'])); ea+=len(A); eb+=len(B); both+=len(A&B)
    print(x,ea,y,eb,'same place wrong in both',both,'-> flagged by comparing',ea-both,'of',ea)
