import glob,os
print(open("/tmp/chain.log").read()[-300:], open("/tmp/vl.log").read()[-100:] if os.path.exists("/tmp/vl.log") else "")
for f in ('fb20','fb21'):
    p=f'/tmp/{f}.log'
    if os.path.exists(p):
        L=[l for l in open(p).read().replace('\r','\n').splitlines() if l.startswith(('P ','ERR','FB')) or 'Error' in l]; print(f,len(L),L[-2:],'loops',sum('LOOP' in l for l in L),'err',sum('ERR' in l for l in L))
print('pages',len(glob.glob('/tmp/book2/*.json')))
