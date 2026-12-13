for f in('b4r','rr'):
    L=[l[:200] for l in open(f'/tmp/{f}.log').read().replace('\r','\n').splitlines() if l.startswith(('CHUN','ACC','BENCH','RR','ERR')) or 'Error' in l]; print(f,L)
