import sys,json,re,time,math,glob,os,random,subprocess,requests,ast,statistics as st,traceback
import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
GPU,PORT,VAR=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3].split(',')
os.environ['CUDA_VISIBLE_DEVICES']=str(GPU)
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
os.makedirs('/tmp/bench6',exist_ok=True); B='/kaggle/input/datasets/hittungtran/ai4i-ocr-book-questions/eval/'
Q=[json.loads(l) for l in open(B+'questions.jsonl')]; G={}
for l in open(B+'gold.jsonl'): x=json.loads(l); G[x['id']]=x
def tab(t):
    return '\n'.join(' | '.join(x.strip() for x in re.split(r'<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed)>',r)[1:]) for r in t.split('<nl>') if re.search(r'<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed)>',r))
ch=[]
for f in sorted(glob.glob('/tmp/book3/*.json')):
    d=json.load(open(f)); w=d['text'].replace('[LOOP]','').split(); i=0
    while i<len(w):
        ch.append((d['pdf'],' '.join(w[i:i+220])))
        if i+220>=len(w): break
        i+=170
    for t in d['tables']:
        ch.append((d['pdf'],(' ; '.join(re.findall(r'B[ảáàa]ng\s*\d[^\n]{0,120}',d['text']))+'\n'+tab(t['text']))[:2500]))
P=[c[0] for c in ch]; T=[c[1] for c in ch]; N=len(T)
tok=lambda s:re.findall(r'\w+',s.lower())
DD=[Counter(tok(t)) for t in T]; DL=np.array([sum(d.values()) for d in DD]); av=DL.mean(); df=Counter(w for d in DD for w in d); inv={}
for i,d in enumerate(DD):
    for w,c in d.items(): inv.setdefault(w,[]).append((i,c))
def bm25(q):
    s=np.zeros(N)
    for w in set(tok(q)):
        if w in inv:
            idf=math.log(1+(N-df[w]+.5)/(df[w]+.5))
            for i,c in inv[w]: s[i]+=idf*c*2.2/(c+1.2*(.25+.75*DL[i]/av))
    return s
EM={'e5':('multilingual-e5-small','query: ','passage: '),'vnemb':('Vietnamese_Embedding','','')}
need={'vnemb' if v=='vnemb' else 'e5' for v in VAR}; em={}
for n in need:
    m,a,b=EM[n]; e=SentenceTransformer('/tmp/m/'+m,device='cuda',model_kwargs={'dtype':torch.float16}); em[n]=(e,a,e.encode([b+t for t in T],normalize_embeddings=True,batch_size=16))
def retrieve(text,n,k):
    e,a,M=em[n]; s2=M@e.encode([a+text],normalize_embeddings=True)[0]; o=np.zeros(N)
    for s in(bm25(text),s2):
        r=(-s).argsort()[:50]; o[r]+=1/(60+np.arange(50))
    return [T[j] for j in (-o).argsort()[:k]]
tk=AutoTokenizer.from_pretrained('/tmp/m/Qwen3.5-4B')
sv=subprocess.Popen(['/tmp/lc/build/bin/llama-server','-m','/tmp/m/gguf/Qwen3.5-4B-Q8_0.gguf','-ngl','99','-c','18432','-np','3','--port',str(PORT)],stdout=open(f'/tmp/sv6_{PORT}.log','w'),stderr=subprocess.STDOUT)
for _ in range(90):
    try:
        if requests.get(f'http://127.0.0.1:{PORT}/health',timeout=2).ok: break
    except Exception: pass
    time.sleep(2)
def call(p,n,**k): 
    r=requests.post(f'http://127.0.0.1:{PORT}/completion',json=dict(dict(prompt=p,n_predict=n,temperature=0,cache_prompt=True),**k),timeout=200); r.raise_for_status(); return r.json()
tpl=lambda u:tk.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def letters(p):
    r=call(p,1,n_probs=40); pr={}
    for z in r['completion_probabilities'][0]['top_logprobs']:
        k=z['token'].strip()
        if len(k)==1 and k in 'ABCD' and k not in pr: pr[k]=math.exp(z['logprob'])
    s=sum(pr.values()) or 1; return [pr.get(k,0)/s for k in 'ABCD']
num=lambda s:bool(re.search(r'\d',s)) and bool(re.search(r'bao nhiêu|tính|mấy|tối đa|tối thiểu|bằng',s.lower()))
REA='Suy luận ngắn gọn từng bước (tối đa 120 từ), rồi ghi dòng cuối: Đáp án: <chữ cái>.'
def ans(s):
    z=re.findall(r'[ĐđDd]áp án[^A-D]{0,15}([A-D])\b',s); return z[-1] if z else None
def direct(u): p=letters(tpl(u+'Chỉ trả lời một chữ cái A, B, C hoặc D.')); return 'ABCD'[int(np.argmax(p))],p
def cot(u):
    s=call(tpl(u+REA),640)['content']; a=ans(s); body=re.split(r'\**[ĐđDd]áp án',s)[0] if a else s
    p=letters(tpl(u+REA)+body.rstrip()+'\n\nĐáp án: '); return (a or 'ABCD'[int(np.argmax(p))]),p,s,a is None
def vote(u):
    with ThreadPoolExecutor(3) as ex: S=list(ex.map(lambda sd:call(tpl(u+REA),640,temperature=.6,top_p=.95,seed=sd)['content'],(1,2,3)))
    A=[ans(s) for s in S]; c=Counter(a for a in A if a)
    if not c: return direct(u)[0],0,S
    a,n=c.most_common(1)[0]; return a,n/3,S
OK=(ast.Module,ast.Assign,ast.Expr,ast.Name,ast.Load,ast.Store,ast.Constant,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.Pow,ast.USub,ast.UAdd,ast.Call,ast.Compare,ast.IfExp,ast.Lt,ast.Gt,ast.LtE,ast.GtE,ast.Eq,ast.NotEq,ast.List,ast.Tuple,ast.keyword)
FN={k:getattr(math,k) for k in('log2','log10','log','sqrt','ceil','floor','pi')}; FN.update(min=min,max=max,round=round,abs=abs,int=int,float=float,sum=sum,len=len,bin=bin)
def run_code(c):
    out=[]; t=ast.parse(c)
    for n in ast.walk(t):
        if not isinstance(n,OK): raise ValueError('node '+type(n).__name__)
        if isinstance(n,ast.Call) and not(isinstance(n.func,ast.Name) and (n.func.id in FN or n.func.id=='print')): raise ValueError('call')
        if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Pow) and not(isinstance(n.right,ast.Constant) and abs(n.right.value)<=64 or isinstance(n.right,(ast.Name,ast.UnaryOp,ast.BinOp))): raise ValueError('pow')
    env=dict(FN,print=lambda *a:out.append(' '.join(map(str,a))),__builtins__={}); exec(compile(t,'c','exec'),env); return '\n'.join(out)[:400]
def calc(u):
    s=call(tpl(u+'Viết một đoạn Python ngắn tính các giá trị cần thiết để trả lời. Chỉ dùng phép gán, phép tính, print và các hàm log2, log10, sqrt, ceil, floor, min, max, round. Không import, không vòng lặp, không định nghĩa hàm, không f-string. Chỉ ghi mã trong ```python ... ```.'),400)['content']
    m=re.search(r'```(?:python)?\n(.*?)```',s,re.S); c=(m[1] if m else s); err=None
    try: r=run_code(c)
    except Exception as e: err=repr(e)[:100]; r=None
    if r is None or not r.strip(): return None,None,s,err or 'empty'
    p=letters(tpl(u+f'Kết quả tính bằng máy tính từ đoạn mã:\n{c}\nKết quả in ra:\n{r}\nChỉ trả lời một chữ cái A, B, C hoặc D.')); return 'ABCD'[int(np.argmax(p))],p,s+'\n=>'+r,None
for v in VAR:
    out=[]
    for q in Q:
        rng=random.Random(q['id']); o=list('ABCD'); rng.shuffle(o); gl='ABCD'[o.index(G[q['id']]['answer'])]
        rt=num(q['question'])
        if v in('vote','calc') and not rt: continue
        e,k=('vnemb',4) if v=='vnemb' else ('e5',2); t0=time.time(); x=dict(id=q['id'],gold=gl,route=rt)
        try:
            cx=retrieve(q['question']+' '+' '.join(q['options'].values()),e,k); x['t_ret']=time.time()-t0
            u='Trích sách:\n'+'\n---\n'.join(cx)+'\n\nCâu hỏi trắc nghiệm: '+q['question']+'\n'+'\n'.join(f'{a}. {q["options"][b]}' for a,b in zip('ABCD',o))+'\n'
            if v=='vote': x['pred'],x['conf'],x['raw']=vote(u)
            elif v=='calc':
                a,p,x['raw'],x['err']=calc(u)
                if a is None: a,p,_,_=cot(u)
                x['pred'],x['p']=a,p
            elif rt: x['pred'],x['p'],x['raw'],x['noans']=cot(u)
            else: x['pred'],x['p']=direct(u)
        except Exception as ex: x['pred']='-'; x['fail']=traceback.format_exc()[-300:]
        x['ok']=x['pred']==gl; x['t']=time.time()-t0; out.append(x)
    json.dump(out,open(f'/tmp/bench6/{v}.json','w'),ensure_ascii=False)
    T2=sorted(x['t'] for x in out); print('SYS',v,len(out),'ok',sum(x['ok'] for x in out),'routed ok',sum(x['ok'] for x in out if x['route']),sum(x['route'] for x in out),'fail',sum('fail' in x for x in out),'err',sum(bool(x.get('err')) for x in out),'med',round(st.median(T2),2),'p95',round(T2[int(.95*len(T2))],2),'max',round(T2[-1],1),'ret',round(st.median(x.get('t_ret',0) for x in out),3),flush=True)
sv.terminate(); print('SYS DONE',GPU,flush=True)
