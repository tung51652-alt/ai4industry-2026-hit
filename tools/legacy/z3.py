import glob
for f in sorted(glob.glob('/tmp/book2/*.json')): print('@@J'+open(f).read())
for f in sorted(glob.glob('/tmp/bench/*.json')): print('@@B'+f[11:]+'\t'+open(f).read())
