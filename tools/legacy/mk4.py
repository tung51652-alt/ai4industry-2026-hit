b=open('bench_body.py').read().replace('/tmp/book_out','/tmp/book2').replace("R='/tmp/bench'","R='/tmp/bench3'").replace('max_new_tokens=320','max_new_tokens=512')
i=b.index("run('none',None,0)")
b=b[:i]+'''num=lambda g:(lambda s:bool(re.search(r'\\d',s)) and bool(re.search(r'bao nhiêu|tính|mấy|tối đa|tối thiểu|bằng',s.lower())))(next(q['question'] for q in Q if q['id']==g['id']))
sub=lambda g:num(g) or g['type']=='tinh_toan'
for q in Q: G[q['id']]['id']=q['id']
run('cotsub_bm25+e5+rerank_k4','bm25+e5+rerank',4,'cot',sub)
run('cotsub_bm25+vnemb_k4','bm25+vnemb',4,'cot',sub)
run('cotsub_bm25+e5_k2','bm25+e5',2,'cot',sub)
print('BENCH DONE',flush=True)
'''
compile(b,'b4','exec')
v='''import torch,os,json,cv2,numpy as np,traceback
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText
p='/tmp/m/Qwen3-VL-4B-Instruct'; os.makedirs('/tmp/reread',exist_ok=True)
pr=AutoProcessor.from_pretrained(p); m=AutoModelForImageTextToText.from_pretrained(p,dtype=torch.float16,device_map={'':0}).eval()
for n in (115,122,132,204,209,215,232,237,250):
    try:
        os.system(f'pdftoppm -r 200 -f {n} -l {n} -x 461 -y 561 -W 1231 -H 1831 -gray -singlefile -png /tmp/m/book/Data-AI4I-Hackathon.pdf /tmp/rr')
        im=Image.open('/tmp/rr.png').convert('RGB'); W,H=im.size; bl=np.array(im.convert('L'))<128; rs=bl[:,20:-60].sum(1)<3
        def cut(y):
            c=[j for j in range(int(y-.12*H),int(y+.12*H)) if rs[max(0,j-4):j+5].all()]; return min(c,key=lambda j:abs(j-y)) if c else int(y)
        cs=[0,cut(H*.36),cut(H*.68),H]; s='';cap=False
        for a,e in zip(cs,cs[1:]):
            x=pr.apply_chat_template([{'role':'user','content':[{'type':'image','image':im.crop((0,a,W,e))},{'type':'text','text':'Chép lại chính xác toàn bộ chữ trong ảnh, giữ đúng dấu tiếng Việt, không sửa, không thêm. Bảng thì ghi dạng Markdown. Chỉ ghi nội dung.'}]}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt').to(m.device)
            x['pixel_values']=x['pixel_values'].half()
            with torch.no_grad(): g=m.generate(**x,max_new_tokens=1200,do_sample=False,use_cache=True)
            cap|=g.shape[1]-x['input_ids'].shape[1]>=1200; s+=pr.decode(g[0][x['input_ids'].shape[1]:],skip_special_tokens=True)+'\\n'
        json.dump(dict(pdf=n,text=s,hit_limit=bool(cap)),open(f'/tmp/reread/{n}.json','w'),ensure_ascii=False); print('RR',n,len(s),cap,flush=True)
    except Exception: print('ERR',n,traceback.format_exc()[-300:],flush=True)
print('RR DONE',flush=True)
'''
compile(v,'v','exec')
open('n6.py','w').write(f'''import subprocess
open('/tmp/bench4.py','w').write({b!r}); open('/tmp/rr.py','w').write({v!r})
subprocess.Popen('cd /tmp; nohup setsid python bench4.py Qwen3.5-4B 1 > b4r.log 2>&1 &',shell=True)
subprocess.Popen('cd /tmp; nohup setsid python rr.py > rr.log 2>&1 &',shell=True); print('started')
''')
