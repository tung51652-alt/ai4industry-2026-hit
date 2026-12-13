import json,re
E='/home/trantung/LearnAI/AI4Industry_Hackathon/eval/'
G={};Q={}
for l in open(E+'mang-cong-nghiep/questions_draft.jsonl'): x=json.loads(l); G[x['id']]=x
R={}
for l in open(E+'ket_qua/bench_full.tsv'):
    n,j=l.rstrip('\n').split('\t',1); R[n[:-5].replace('Qwen3.5-4B_','')]={o['id']:o for o in json.loads(j)}
dev=[i for i in G if G[i]['chapter'] in(1,2)]; te=[i for i in G if i not in set(dev)]
c=lambda o,ids,f=lambda i:True:(lambda s:f'{sum(o[i]["ok"] for i in s)}/{len(s)}')([i for i in ids if i in o and f(i)])
calc=lambda i:G[i]['type']=='tinh_toan'
for n,o in R.items(): print(n,len(o),'dev',c(o,dev),'test',c(o,te),'| calc dev',c(o,dev,calc),'test',c(o,te,calc),'| other dev',c(o,dev,lambda i:not calc(i)),'test',c(o,te,lambda i:not calc(i)))
C=R.get('cot_all_bm25+e5_k4')
if C:
    import statistics as st
    t=sorted(x['t'] for x in C.values()); print('cot time med',st.median(t),'p95',t[int(.95*len(t))],'noans',sum(x['pred']=='-' for x in C.values()))
    num=lambda i:bool(re.search(r'\d',G[i]['question'])) and bool(re.search(r'bao nhiêu|tính|mấy|tối đa|tối thiểu|bằng',G[i]['question'].lower()))
    for b in [n for n in R if n not in('none','cot_all_bm25+e5_k4')]:
        o=R[b]
        for lab,rt in[('type(oracle)',calc),('regex',num)]+[(f'conf<{th}',(lambda i,th=th:max(o[i]['p'])<th)) for th in(.5,.7,.9,.95)]+[('regex&conf<.9',lambda i:num(i) and max(o[i]['p'])<.9)]:
            f=lambda ids:f"{sum((C if rt(i) and C[i]['pred']!='-' else o)[i]['ok'] for i in ids)}/{len(ids)}"
            print(b,lab,'dev',f(dev),'test',f(te),'cot used',sum(rt(i) for i in G))
for b,o in R.items():
    if b.startswith('cot') or b=='none': continue
    for nm,ids in(('dev',dev),('test',te)):
        print('CONF',b,nm,[(th,sum(max(o[i]['p'])>=th for i in ids),sum(o[i]['ok'] for i in ids if max(o[i]['p'])>=th)) for th in(.7,.9,.95)])
