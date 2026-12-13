import json
E='/home/trantung/LearnAI/AI4Industry_Hackathon/eval/'
G={}
for l in open(E+'mang-cong-nghiep/gold.jsonl'): x=json.loads(l); G[x['id']]=x
for l in open(E+'ket_qua/bench_ghep.tsv'):
    n,j=l.rstrip('\n').split('\t',1); o={x['id']:x for x in json.loads(j)}
    f=lambda c,t:(lambda s:f"{sum(o[i]['ok'] for i in s)}/{len(s)}")([i for i in o if (G[i]['chapter']<3)==c and (t is None or (G[i]['type']=='tinh_toan')==t)])
    T=sorted(x['t'] for x in o.values()); print(n[:-5],len(o),sum(x['ok'] for x in o.values()),'dev',f(True,None),'test',f(False,None),'calc dev',f(True,True),'calc test',f(False,True),'noans',sum(x['pred']=='-' for x in o.values()),'med',round(T[len(T)//2],2),'p95',round(T[int(.95*len(T))],2))
