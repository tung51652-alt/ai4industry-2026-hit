import json
from collections import defaultdict
E='/home/trantung/LearnAI/AI4Industry_Hackathon/eval/'
G={}
for l in open(E+'mang-cong-nghiep/gold.jsonl'): x=json.loads(l); G[x['id']]=x
R={}
for l in open(E+'ket_qua/bench_ch1-2.tsv'):
    n,j=l.rstrip('\n').split('\t',1); R[n[:-5]]={o['id']:o for o in json.loads(j)}
for n,o in sorted(R.items()):
    t=defaultdict(list)
    for i,x in o.items(): t[G[i]['type']].append(x['ok'])
    print(n,len(o),sum(x['ok'] for x in o.values()),{k:f'{sum(v)}/{len(v)}' for k,v in t.items()})
for m in('Qwen3.5-4B','Qwen3.5-2B'):
    c=R.get(m+'_cot_calc_bm25+e5+rerank_k4'); 
    if c:
        print(m,'COT',sum(x['ok'] for x in c.values()),len(c),'noanswer',sum(x['pred']=='-' for x in c.values()),'t',sorted(x['t'] for x in c.values())[len(c)//2])
        for b in('bm25+e5+rerank_k4','bm25+e5_k4'):
            if m+'_'+b in R: print('  same Qs direct',b,sum(R[m+'_'+b][i]['ok'] for i in c))
    for b in('bm25+e5_k4','bm25+e5_k8','oracle'):
        o=R.get(m+'_'+b)
        if o:
            s=[(max(x['p']),x['ok']) for x in o.values()]
            print(m,b,'conf',[(th,sum(p>=th for p,_ in s),round(sum(k for p,k in s if p>=th)/max(1,sum(p>=th for p,_ in s)),3)) for th in(.5,.7,.9,.95,.99)])
