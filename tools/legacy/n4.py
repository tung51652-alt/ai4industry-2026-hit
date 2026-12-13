import os,glob
for f in ('chain3','fb20','fb21','b3d','b3c','vltab'):
    p=f'/tmp/{f}.log'
    if os.path.exists(p):
        L=[l for l in open(p).read().replace('\r','\n').splitlines() if l.startswith(('P ','ERR','FB','CHUN','RET','ACC','BENCH','VT','CHAIN3')) or 'Error' in l]; print(f,len(L)); print('\n'.join(L if f[:2]=='b3' else L[-2:]))
print('pages',len(glob.glob('/tmp/book2/*.json')))
