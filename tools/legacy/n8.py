import glob
for f in sorted(glob.glob('/tmp/reread/*.json')): print('@@R'+open(f).read())
