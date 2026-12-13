import glob,os
print(open('/tmp/chain.log').read()[-300:])
for f in ('fb20','fb21','b4','b2'):
    p=f'/tmp/{f}.log'
    if os.path.exists(p):
        L=[l for l in open(p).read().replace('\r','\n').splitlines() if l.startswith(('P ','ERR','FB','QUE','CHU','RET','ACC','BENCH')) or 'Error' in l]; print(f,len(L)); print('\n'.join(L if f[0]=='b' else L[-3:]))
print('pages',len(glob.glob('/tmp/book2/*.json')))
