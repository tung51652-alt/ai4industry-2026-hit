import json,re
E='/home/trantung/LearnAI/AI4Industry_Hackathon/eval/'
G={}
for l in open(E+'mang-cong-nghiep/questions_draft.jsonl'): x=json.loads(l); G[x['id']]=x
R={}
for l in open(E+'ket_qua/bench_ghep.tsv'):
    n,j=l.rstrip('\n').split('\t',1); R[n[:-5]]={o['id']:o for o in json.loads(j)}
num=lambda i:(lambda s:bool(re.search(r'\d',s)) and bool(re.search(r'bao nhiêu|tính|mấy|tối đa|tối thiểu|bằng',s.lower())))(G[i]['question'])
print('regex n',sum(map(num,G)))
def comb(a,b,lab):
    A,B=R[a],R[b]
    for nm,rt in(('regex',num),('regex&p<.9',lambda i:num(i) and max(A[i]['p'])<.9)):
        pk=lambda i:B[i] if rt(i) and i in B and B[i]['pred']!='-' else A[i]
        tm=sorted(A[i]['t']+(B[i]['t'] if rt(i) and i in B else 0) for i in G)
        f=lambda t:sum(pk(i)['ok'] for i in G if (G[i]['chapter']<3)==t)
        print(lab,nm,'dev',f(True),'test',f(False),'tot',f(True)+f(False),'cot',sum(rt(i) for i in G),'t med',round(tm[132],2),'p95',round(tm[251],2),'max',round(tm[-1],1))
for q in('Q8_0','Q4_K_M'):
    for k in(2,4): comb(f'llama-{q}_direct_bm25+e5_k2',f'llama-{q}_cotsub_bm25+e5_k{k}',f'{q} k2+cot k{k}')
comb('Qwen3.5-4B_bm25+e5_k2','Qwen3.5-4B_cotsub_bm25+e5_k4','FP16 k2+cot k4')
comb('Qwen3.5-4B_bm25+vnemb_k4','Qwen3.5-4B_cotsub_bm25+vnemb_k4','FP16 vnemb k4')
for a in('Qwen3.5-4B_bm25+e5_k2','llama-Q8_0_direct_bm25+e5_k2','llama-Q4_K_M_direct_bm25+e5_k2'):
    print(a,[(nm,th,sum(max(R[a][i]['p'])>=th for i in G if (G[i]['chapter']<3)==t),sum(R[a][i]['ok'] for i in G if (G[i]['chapter']<3)==t and max(R[a][i]['p'])>=th)) for nm,t in(('dev',True),('test',False)) for th in(.9,.95)])
