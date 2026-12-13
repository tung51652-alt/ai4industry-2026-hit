b=open('bench_body.py').read().replace('/tmp/book_out','/tmp/book2').replace("R='/tmp/bench'","R='/tmp/bench3'; MODE=sys.argv[3]")
b=b.replace('max_new_tokens=320','max_new_tokens=512')
i=b.index("run('none',None,0)")
b=b[:i]+'''if MODE=='direct':
    run('none',None,0)
    for r,k in(('bm25+e5',2),('bm25+e5',4),('bm25+vnemb',2),('bm25+vnemb',4),('bm25',4)): run(f'{r}_k{k}',r,k)
else:
    run('cot_all_bm25+e5_k4','bm25+e5',4,'cot')
print('BENCH DONE',flush=True)
'''
# skip reranker stage: dropped from the design
a=b.index("rt=AutoTokenizer"); z=b.index("print('CHUNKS'"); b=b[:a]+b[z:]
b=b.replace("print('CHUNKS',N,'rerank20 s/q',round(np.mean(rts),3),flush=True)","print('CHUNKS',N,'QUESTIONS',len(Q),flush=True)")
b=b.replace("    hit=lambda","    hit=lambda")
# also report retrieval for dev/test chapters
b=b.replace("# ---- LLM","""for lab,cs in(('dev12',(1,2)),('test345',(3,4,5))):
    for n,s in S.items():
        r=rk(s); ix=[i for i,q in enumerate(Q) if G[q['id']]['chapter'] in cs]
        print('RETS',lab,n,len(ix),{k:round(float(np.mean([bool(set(P[r[i][:k]])&set(G[Q[i]['id']]['pdf_pages'])) for i in ix])),3) for k in(1,2,4,8)},flush=True)
# ---- LLM""")
compile(b,'b3','exec'); open('bench3_body.py','w').write(b)
v=open('mm_body.py').read()
t='''import torch,glob,json,os,time,traceback
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText
p='/tmp/m/Qwen3-VL-4B-Instruct'; os.makedirs('/tmp/vl_tab',exist_ok=True)
pr=AutoProcessor.from_pretrained(p); m=AutoModelForImageTextToText.from_pretrained(p,dtype=torch.float16,device_map={'':0}).eval()
for f in sorted(glob.glob('/tmp/book2/*.json')):
    d=json.load(open(f))
    for j,tb in enumerate(d['tables']):
        o=f"/tmp/vl_tab/{d['pdf']:03d}_{j}.json"
        if os.path.exists(o): continue
        try:
            os.system(f"pdftoppm -r 200 -f {d['pdf']} -l {d['pdf']} -x 461 -y 561 -W 1231 -H 1831 -gray -singlefile -png /tmp/m/book/Data-AI4I-Hackathon.pdf /tmp/vlp")
            im=Image.open('/tmp/vlp.png').convert('RGB'); y0,y1,_,_=tb['box']; c=im.crop((0,y0,im.width,y1)); t=time.time()
            x=pr.apply_chat_template([{'role':'user','content':[{'type':'image','image':c},{'type':'text','text':'Chép lại bảng trong ảnh thành bảng Markdown, đúng từng ô. Chỉ ghi bảng. Nếu ảnh không phải bảng, chỉ ghi: KHÔNG PHẢI BẢNG.'}]}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt').to(m.device)
            x['pixel_values']=x['pixel_values'].half()
            with torch.no_grad(): g=m.generate(**x,max_new_tokens=1400,do_sample=False,use_cache=True,max_time=150)
            json.dump(dict(pdf=d['pdf'],j=j,vl=pr.decode(g[0][x['input_ids'].shape[1]:],skip_special_tokens=True),paddle=tb['text']),open(o,'w'),ensure_ascii=False)
            print('VT',d['pdf'],j,round(time.time()-t,1),flush=True)
        except Exception: print('ERR',d['pdf'],traceback.format_exc()[-300:],flush=True)
print('VT DONE',flush=True)
'''
compile(t,'t','exec')
open('n3.py','w').write(f'''import subprocess
open('/tmp/bench3.py','w').write({b!r}); open('/tmp/vltab.py','w').write({t!r})
open('/tmp/chain3.sh','w').write("""cd /tmp
until grep -q 'OCR DONE' chain.log && grep -q COPY2 chain.log; do sleep 10; done
(python bench3.py Qwen3.5-4B 1 cot > b3c.log 2>&1) & A=$!
(python bench3.py Qwen3.5-4B 0 direct > b3d.log 2>&1; python vltab.py > vltab.log 2>&1) & B=$!
wait $A $B; echo CHAIN3 DONE
""")
subprocess.Popen('nohup setsid bash /tmp/chain3.sh > /tmp/chain3.log 2>&1 &',shell=True); print('chained')
''')
