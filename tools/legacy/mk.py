import base64,gzip
b=open('fb_body.py').read()
b=b.replace('/tmp/book_out','/tmp/book2').replace('range(1+g,272,2)','range(117+g,272,2)')
old=b[b.index("        s,k=go(im,'OCR:')"):b.index("        tb=[]")]
new='''        bl=np.array(im.convert('L'))<128; rs=bl[:,20:-60].sum(1)<3; tbs=tables(im)
        def cutat(y):
            c=[j for j in range(int(y-.12*H),int(y+.12*H)) if rs[max(0,j-4):j+5].all() and not any(a<j<e for a,e,_,_ in tbs)]
            return min(c,key=lambda j:abs(j-y)) if c else int(y)
        cs=[0,cutat(H*.36),cutat(H*.68),H]; s='';lp=False;k=0
        if ink>0.002:
            for a,e in zip(cs,cs[1:]):
                if e-a<30 or (bl[a:e].mean()<0.001): continue
                q,kk=go(im.crop((0,a,W,e)),'OCR:',900); k+=kk
                if looped(q,kk,900): lp=True; q=q[:200]+' [LOOP]'
                s+=q+'\\n'
'''
b=b.replace(old,new).replace('in tables(im)','in tbs'); compile(b,'fb2','exec'); open('fb2_body.py','w').write(b)
d=base64.b64encode(gzip.compress(open('/home/trantung/LearnAI/AI4Industry_Hackathon/ocr/chuong1-2_cat_nho.jsonl','rb').read())).decode()
open('n1.py','w').write(f'''import subprocess,base64,gzip,json,os
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; ls /kaggle/input/datasets/hittungtran",shell=True,capture_output=True,text=True).stdout)
os.makedirs('/tmp/book2',exist_ok=True)
for l in gzip.decompress(base64.b64decode("{d}")).decode().splitlines():
    r=json.loads(l); open('/tmp/book2/%03d.json'%r['pdf'],'w').write(l)
print('restored',len(os.listdir('/tmp/book2')))
open('/tmp/fb2.py','w').write({b!r})
open('/tmp/chain.sh','w').write("""cd /tmp; mkdir -p m; A=/kaggle/input/datasets/hittungtran
(HF_HOME=/tmp/hf python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-VL-4B-Instruct',local_dir='/tmp/m/Qwen3-VL-4B-Instruct')" > vl.log 2>&1; echo VL END >> vl.log) &
cp -r $A/ai4i-ocr-book-questions/book $A/ai4i-ocr-book-questions/ocr_models m/; echo COPY1
(for p in multilingual-e5-small Vietnamese_Reranker Vietnamese_Embedding Qwen3.5-4B; do cp -r $A/ai4i-models/$p m/; done; echo COPY2) &
python fb2.py 0 > fb20.log 2>&1 & P0=$!; python fb2.py 1 > fb21.log 2>&1 & P1=$!
wait $P0 $P1; echo OCR DONE
""")
subprocess.Popen('nohup setsid bash /tmp/chain.sh > /tmp/chain.log 2>&1 &',shell=True)
''')
