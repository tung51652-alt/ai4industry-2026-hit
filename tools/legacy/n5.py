import glob
for d,t in(('book2','J'),('bench3','B'),('vl_tab','V')):
    for f in sorted(glob.glob(f'/tmp/{d}/*.json')): print('@@'+t+f.split('/')[-1]+'\t'+open(f).read())
