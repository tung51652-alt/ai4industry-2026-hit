import json,re,unicodedata
G=json.load(open('gt.json'))
def n(s):
    s=unicodedata.normalize('NFC',s); s=re.sub(r'\$|\\textcircled|\\Omega|[*#•\-–_<>{}^]|\\[()]',lambda m:'Ω' if 'Omega' in m[0] else '',s); s=s.replace('⁴','4').replace('Ω','Ω')
    return re.sub(r'\s+','',s)
def ed(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(p[j]+1,q[-1]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
for l in open('mm_all.jsonl'):
    k,R=json.loads(l); e=t=0; per={}
    for g in G:
        if g in R: d=ed(n(G[g]),n(R[g]['text'])); e+=d; t+=len(n(G[g])); per[g]=round(100*d/len(n(G[g])),1)
    print(k,'CER%',round(100*e/max(t,1),2),per,'time',round(sum(R[g]['s'] for g in G if g in R),1))
