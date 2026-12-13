import json,re,time,random,subprocess,requests,os,math,statistics as st
from transformers import AutoTokenizer
C=json.load(open('/tmp/ctx.json')); Q=C['Q']; G={}
for l in open('/kaggle/input/datasets/hittungtran/ai4i-ocr-book-questions/eval/gold.jsonl'): x=json.loads(l); G[x['id']]=x
tk=AutoTokenizer.from_pretrained('/tmp/m/Qwen3.5-4B'); os.makedirs('/tmp/bench5',exist_ok=True)
num=lambda s:bool(re.search(r'\d',s)) and bool(re.search(r'bao nhiêu|tính|mấy|tối đa|tối thiểu|bằng',s.lower()))
ch=lambda u:tk.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def base(i,cx):
    q=Q[i]; r=random.Random(q['id']); o=list('ABCD'); r.shuffle(o); gl='ABCD'[o.index(G[q['id']]['answer'])]
    return 'Trích sách:\n'+'\n---\n'.join(C['ctx'][cx][i])+'\n\nCâu hỏi trắc nghiệm: '+q['question']+'\n'+'\n'.join(f'{k}. {q["options"][v]}' for k,v in zip('ABCD',o))+'\n',gl
for quant in('Q8_0','Q4_K_M'):
    sv=subprocess.Popen(['/tmp/lc/build/bin/llama-server','-m',f'/tmp/m/gguf/Qwen3.5-4B-{quant}.gguf','-ngl','99','-c','8192','-np','1','--port','8099'],env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'},stdout=open(f'/tmp/sv_{quant}.log','w'),stderr=subprocess.STDOUT)
    for _ in range(90):
        try:
            if requests.get('http://127.0.0.1:8099/health',timeout=2).ok: break
        except Exception: pass
        time.sleep(2)
    print('SERVER',quant,subprocess.run('nvidia-smi --query-gpu=memory.used --format=csv,noheader',shell=True,capture_output=True,text=True).stdout.split('\n'),flush=True)
    def call(u,n,**k): return requests.post('http://127.0.0.1:8099/completion',json=dict(prompt=ch(u),n_predict=n,temperature=0,cache_prompt=False,**k),timeout=300).json()
    for name,cx,mode in(('direct_bm25+e5_k2','bm25+e5_k2','d'),('cotsub_bm25+e5_k2','bm25+e5_k2','c'),('cotsub_bm25+e5_k4','bm25+e5_k4','c')):
        out=[]
        for i,q in enumerate(Q):
            if mode=='c' and not(num(q['question']) or G[q['id']]['type']=='tinh_toan'): continue
            u,gl=base(i,cx); t=time.time(); p=None; raw=None
            try:
                if mode=='d':
                    r=call(u+'Chỉ trả lời một chữ cái A, B, C hoặc D.',1,n_probs=40); pr={}
                    for z in r['completion_probabilities'][0]['top_logprobs']:
                        k=z['token'].strip()
                        if k in 'ABCD' and len(k)==1 and k not in pr: pr[k]=math.exp(z['logprob'])
                    s=sum(pr.values()); p=[pr.get(k,0)/s for k in 'ABCD']; a='ABCD'[p.index(max(p))]
                else:
                    r=call(u+'Suy luận ngắn gọn từng bước (tối đa 120 từ), rồi ghi dòng cuối: Đáp án: <chữ cái>.',512); raw=r['content']; z=re.findall(r'[ĐđDd]áp án[^A-D]{0,15}([A-D])\b',raw); a=z[-1] if z else '-'
            except Exception as e: a='-'; raw='ERR '+repr(e)[:200]
            out.append(dict(id=q['id'],pred=a,gold=gl,ok=a==gl,p=p,raw=raw,t=time.time()-t))
        json.dump(out,open(f'/tmp/bench5/llama-{quant}_{name}.json','w'),ensure_ascii=False)
        T=sorted(o['t'] for o in out); print('LACC',quant,name,len(out),sum(o['ok'] for o in out),'noans',sum(o['pred']=='-' for o in out),'err',sum(str(o['raw']).startswith('ERR') for o in out),'med',round(st.median(T),2),'p95',round(T[int(.95*len(T))],2),flush=True)
    sv.terminate(); sv.wait(); time.sleep(3)
print('LBENCH DONE',flush=True)
