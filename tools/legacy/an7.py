import json
E='/home/trantung/LearnAI/AI4Industry_Hackathon/eval/'
G={}
for l in open(E+'mang-cong-nghiep/gold.jsonl'): x=json.loads(l); G[x['id']]=x
R={}
for l in open(E+'ket_qua/bench_he_thong.tsv'):
    n,j=l.rstrip('\n').split('\t',1); R[n[:-5]]={o['id']:o for o in json.loads(j)}
B=R['base']; rt=[i for i in B if B[i]['route']]
dv=lambda s,t:[i for i in s if (G[i]['chapter']<3)==t]
for n,o in R.items():
    for lab,ids in(('routed',rt),('other',[i for i in B if i not in rt])):
        s=[i for i in ids if i in o]
        if s:
            w=sum(o[i]['ok'] and not B[i]['ok'] for i in s); l=sum(B[i]['ok'] and not o[i]['ok'] for i in s); T=sorted(o[i]['t'] for i in s)
            print(n,lab,[f"{sum(o[i]['ok'] for i in dv(s,t))}/{len(dv(s,t))}" for t in(True,False)],'tot',sum(o[i]['ok'] for i in s),'gain',w,'loss',l,'med',round(T[len(T)//2],2),'p95',round(T[int(.95*len(T))],2),'max',round(T[-1],1),'noans',sum(bool(o[i].get('noans')) for i in s))
def cf(n,f,ids,ths):
    o=R[n]; print(n,[(t,sum(f(o[i])>=t for i in ids),sum(o[i]['ok'] for i in ids if f(o[i])>=t)) for t in ths])
cf('base',lambda x:max(x['p']),[i for i in B if i not in rt],(.7,.9,.95)); cf('base',lambda x:max(x['p']),rt,(.7,.9,.99))
if 'vote' in R: cf('vote',lambda x:x['conf'],rt,(.6,1))
if 'calc' in R: cf('calc',lambda x:max(x['p']),rt,(.7,.9,.99)); print('calc err',sum(bool(x.get('err')) for x in R['calc'].values()),[x['err'] for x in R['calc'].values() if x.get('err')][:6])
