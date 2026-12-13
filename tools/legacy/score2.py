import json,re,unicodedata
S='/home/trantung/LearnAI/AI4Industry_Hackathon/ocr/so_sanh/'
G=json.load(open(S+'gt.json'))
def n(s):
    s=unicodedata.normalize('NFC',s); s=re.sub(r'```\w*|\\(?:text|mathrm|mathit|left|right|quad)|\\[()\[\]]|\$','',s)
    s=s.replace('\\Leftrightarrow','<=>').replace('⇔','<=>').replace('\\log','log').replace('\\Omega','Ω').replace('\\times','*').replace('₂','2').replace('ₛ','s').replace('⁴','4').replace('Ω','Ω')
    return re.sub(r'[\s*#•·\-–_{}^\\"“”]','',s)
def ed(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(p[j]+1,q[-1]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
X='XXXXXX'; GT={i:X for i in list(range(1,9))+[15,16,17]}
GT.update({9:'.X....',10:'.X....',18:'...XX.',19:'...XX.',20:'..X..X',21:'..X..X'}); GT.update({i:'X.X..X' for i in(11,12,13,14)}); GT.update({i:'.....1' for i in(22,23,24)})
def rows(t):
    if '<td' in t: return [re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>',r,re.S) for r in re.findall(r'<tr[^>]*>(.*?)</tr>',t,re.S)]
    if '<nl>' in t: return [re.split(r'<[fel]cel>',r)[1:] for r in t.split('<nl>')]
    return [r.strip().strip('|').split('|') for r in t.splitlines() if '|' in r]
N100=['13.5']*3+['24']*3+['110','110','250','110','250','500','900','900','400','1900','1300','650','1000','1500','500','1900','1900','1900']
res=[]
for l in open(S+'mm_vong2.jsonl'):
    k,R=json.loads(l); e={g:ed(n(G[g]),n(R[g]['text'])) for g in G if g in R}; t=sum(len(n(G[g])) for g in e); tb=None
    if 'b189' in R:
        bad=0;seen=set()
        for r in rows(R['b189']['text']):
            r=[c.strip() for c in r]
            if r and re.fullmatch(r'\d\d',r[0]) and int(r[0]) in GT:
                seen.add(int(r[0])); v=''.join('X' if c.upper() in('X','×') else '1' if '1' in c else '.' for c in r[2:8]).ljust(6,'?'); bad+=sum(a!=b for a,b in zip(v,GT[int(r[0])]))
        tb=bad+6*(24-len(seen))
    n100=None
    if 'b100' in R:
        z=[c.replace(',','.').strip() for r in rows(R['b100']['text']) for c in r[1:] if re.fullmatch(r'\s*[\d.,]+\s*',c)]; n100=sum(a!=b for a,b in zip(z,N100))+abs(len(z)-len(N100))
    res.append((sum(e.values())/max(t,1)*100,k,e,tb,n100,round(sum(x['s'] for x in R.values()),0),len(R)))
for r in sorted(res): print(f'{r[0]:.2f}%',r[1],r[2],'modbus',r[3],'b100',r[4],'time',r[5],'parts',r[6])
