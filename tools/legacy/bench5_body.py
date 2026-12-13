# retrieval + MCQ logit benchmark. argv: LLM gpu
import sys,json,re,time,math,glob,os,torch,numpy as np,random
LLM,g=sys.argv[1],int(sys.argv[2]); dev=f'cuda:{g}'; R='/tmp/bench5'; os.makedirs(R,exist_ok=True)
B='/kaggle/input/datasets/hittungtran/ai4i-ocr-book-questions/eval/'
Q=[json.loads(l) for l in open(B+'questions.jsonl')]; G={}
for l in open(B+'gold.jsonl'): x=json.loads(l); G[x['id']]=x
# ---- corpus
def tab(t):
    rows=[]
    for r in t.split('<nl>'):
        c=[x for x in re.split(r'<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed)>',r)][1:]
        if c: rows.append(' | '.join(x.strip() for x in c))
    return '\n'.join(rows)
ch=[]
for f in sorted(glob.glob('/tmp/book3/*.json')):
    d=json.load(open(f)); 
    if d['pdf']<16: continue
    w=d['text'].replace('[LOOP]','').split(); i=0
    while i<len(w):
        ch.append((d['pdf'],' '.join(w[i:i+220])))
        if i+220>=len(w): break
        i+=170
    for t in d['tables']:
        cap=' ; '.join(re.findall(r'B[ảáàa]ng\s*\d[^\n]{0,120}',d['text']))
        ch.append((d['pdf'],(cap+'\n'+tab(t['text']))[:2500]))
P=np.array([c[0] for c in ch]); T=[c[1] for c in ch]
tok=lambda s:re.findall(r'\w+',s.lower())
from collections import Counter
D=[Counter(tok(t)) for t in T]; DL=np.array([sum(d.values()) for d in D]); av=DL.mean(); N=len(D); df=Counter(w for d in D for w in d)
inv={}
for i,d in enumerate(D):
    for w,c in d.items(): inv.setdefault(w,[]).append((i,c))
def bm25(q):
    s=np.zeros(N)
    for w in set(tok(q)):
        if w in inv:
            idf=math.log(1+(N-df[w]+.5)/(df[w]+.5))
            for i,c in inv[w]: s[i]+=idf*c*2.2/(c+1.2*(.25+.75*DL[i]/av))
    return s
qt=[q['question']+' '+' '.join(q['options'].values()) for q in Q]; qq=[q['question'] for q in Q]
S={'bm25':np.stack([bm25(q) for q in qt])}
from sentence_transformers import SentenceTransformer
for n,m,a,b in(('e5','multilingual-e5-small','query: ','passage: '),('vnemb','Vietnamese_Embedding','','')):
    e=SentenceTransformer('/tmp/m/'+m,device=dev,model_kwargs={'dtype':torch.float16})
    S[n]=e.encode([a+q for q in qt],normalize_embeddings=True)@e.encode([b+t for t in T],normalize_embeddings=True,batch_size=16).T; del e; torch.cuda.empty_cache()
def rk(s): return (-s).argsort(1)[:,:50]
def rrf(*ns):
    o=np.zeros((len(Q),N))
    for n in ns:
        for i,r in enumerate(rk(S[n])): o[i,r]+=1/(60+np.arange(50))
    return o
S['bm25+e5']=rrf('bm25','e5'); S['bm25+vnemb']=rrf('bm25','vnemb')
from transformers import AutoTokenizer,AutoModelForSequenceClassification,AutoModelForCausalLM
rt=AutoTokenizer.from_pretrained('/tmp/m/Vietnamese_Reranker'); rm=AutoModelForSequenceClassification.from_pretrained('/tmp/m/Vietnamese_Reranker',dtype=torch.float16).to(dev).eval()
rts=[]
for base in('bm25','bm25+e5'):
    o=np.full((len(Q),N),-1e9)
    for i in range(len(Q)):
        c=rk(S[base])[i][:20]; t=time.time()
        x=rt([[qt[i],T[j]] for j in c],padding=True,truncation=True,max_length=512,return_tensors='pt').to(dev)
        with torch.no_grad(): o[i,c]=rm(**x).logits.flatten().float().cpu().numpy()
        rts.append(time.time()-t)
    S[base+'+rerank']=o
del rm; torch.cuda.empty_cache()
print('CHUNKS',N,'rerank20 s/q',round(np.mean(rts),3),flush=True)
for n,s in S.items():
    r=rk(s); hit=lambda k:np.mean([bool(set(P[r[i][:k]])&set(G[q['id']]['pdf_pages'])) for i,q in enumerate(Q)])
    print('RET',n,{k:round(float(hit(k)),3) for k in(1,3,4,8)},flush=True)
# ---- LLM
tk=AutoTokenizer.from_pretrained('/tmp/m/'+LLM); m=AutoModelForCausalLM.from_pretrained('/tmp/m/'+LLM,dtype=torch.float16,device_map={'':g}).eval()
ids=[tk.encode(c,add_special_tokens=False)[0] for c in 'ABCD']
def prompt(q,ctx,opts):
    c=('Trích sách:\n'+'\n---\n'.join(ctx)+'\n\n') if ctx else ''
    return c+'Câu hỏi trắc nghiệm: '+q+'\n'+'\n'.join(f'{k}. {v}' for k,v in zip('ABCD',opts))+'\n'
def enc(u): return tk(tk.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt').to(dev)
def score(u):
    with torch.no_grad(): l=m(**enc(u+'Chỉ trả lời một chữ cái A, B, C hoặc D.'),logits_to_keep=1).logits[0,-1]
    return torch.softmax(l[ids].float(),0).cpu().numpy()
def cot(u):
    x=enc(u+'Suy luận ngắn gọn từng bước (tối đa 120 từ), rồi ghi dòng cuối: Đáp án: <chữ cái>.')
    with torch.no_grad(): o=m.generate(**x,max_new_tokens=512,do_sample=False)
    s=tk.decode(o[0][x['input_ids'].shape[1]:],skip_special_tokens=True); z=re.findall(r'[ĐđDd]áp án[^A-D]{0,15}([A-D])\b',s)
    return z[-1] if z else '-',s
def run(name,ret,k,mode='score',sub=None):
    f=f'{R}/{LLM}_{name}.json'
    if os.path.exists(f): return
    out=[]
    for i,q in enumerate(Q):
        if sub and not sub(G[q['id']]): continue
        rng=random.Random(q['id']); order=list('ABCD'); rng.shuffle(order)   # de-bias gold letter
        opts=[q['options'][o] for o in order]; gl='ABCD'[order.index(G[q['id']]['answer'])]
        if ret=='oracle':
            js=[j for j in range(N) if P[j] in G[q['id']]['pdf_pages']][:6]
        elif ret: js=rk(S[ret])[i][:k]
        else: js=[]
        u=prompt(q['question'],[T[j] for j in js],opts); t=time.time(); p=None;raw=None
        if mode=='score': p=score(u); a='ABCD'[int(p.argmax())]; p=p.tolist()
        else: a,raw=cot(u)
        out.append(dict(id=q['id'],pred=a,gold=gl,ok=a==gl,p=p,raw=raw,t=time.time()-t))
    json.dump(out,open(f,'w'),ensure_ascii=False)
    print('ACC',LLM,name,len(out),round(np.mean([o['ok'] for o in out]),4),'s/q',round(float(np.median([o['t'] for o in out])),2),'p95',round(float(np.percentile([o['t'] for o in out],95)),2),flush=True)
# save retrieved context for llama.cpp test
def ctx(ret,k): return [[T[j] for j in rk(S[ret])[n][:k]] for n in range(len(Q))]
json.dump(dict(Q=Q,ctx={f'{r}_k{k}':ctx(r,k) for r,k in(('bm25+e5',2),('bm25+e5',4),('bm25+vnemb',4),('bm25+e5+rerank',4))}),open('/tmp/ctx.json','w'),ensure_ascii=False); print('CTX SAVED',flush=True)
num=lambda s:bool(re.search(r'\d',s)) and bool(re.search(r'bao nhiêu|tính|mấy|tối đa|tối thiểu|bằng',s.lower()))
for q in Q: G[q['id']]['calcq']=num(q['question']) or G[q['id']]['type']=='tinh_toan'
sub=lambda g:g['calcq']
for r,k in(('bm25+e5',2),('bm25+e5',4),('bm25+vnemb',4)): run(f'{r}_k{k}',r,k)
for r,k in(('bm25+e5+rerank',4),('bm25+vnemb',4),('bm25+e5',4),('bm25+e5',2)): run(f'cotsub_{r}_k{k}',r,k,'cot',sub)
print('BENCH DONE',flush=True)
