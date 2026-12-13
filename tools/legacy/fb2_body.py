import sys,time,torch,glob,os,json,re,traceback,cv2,numpy as np
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText
g=int(sys.argv[1]); p='/tmp/m/ocr_models/PaddleOCR-VL-1.6'
os.makedirs('/tmp/book2',exist_ok=True)
pr=AutoProcessor.from_pretrained(p); m=AutoModelForImageTextToText.from_pretrained(p,dtype=torch.float32,device_map={'':g}).eval()
def go(im,task,n=1500):
    x=pr.apply_chat_template([{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':task}]}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt').to(m.device)
    with torch.no_grad(): o=m.generate(**x,max_new_tokens=n,do_sample=False,use_cache=True,max_time=100)
    k=o.shape[1]-x['input_ids'].shape[1]
    return pr.decode(o[0][x['input_ids'].shape[1]:],skip_special_tokens=True),k
def looped(s,k,n): 
    L=[l.strip() for l in s.splitlines() if l.strip()]
    return k>=n or any(len(set(L[i:i+12]))==1 for i in range(len(L)-11))
def tables(im):
    a=255-np.array(im.convert('L')); b=(a>100).astype(np.uint8)*255; H,W=b.shape
    h=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((1,90),np.uint8)); v=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((45,1),np.uint8))
    d=cv2.dilate(h|v,np.ones((9,9),np.uint8)); r=[]
    for c in cv2.findContours(d,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,hh=cv2.boundingRect(c)
        if w<400 or hh<90: continue
        sub=h[y:y+hh,x:x+w]; nr=cv2.connectedComponents(cv2.dilate(sub,np.ones((5,31),np.uint8)))[0]-1
        nc=cv2.connectedComponents(cv2.dilate(v[y:y+hh,x:x+w],np.ones((31,5),np.uint8)))[0]-1
        if nr>=3 and nc>=2: r.append((max(0,y-60),min(H,y+hh+12),x,w))
    return sorted(r)
for n in range(117+g,272,2):
    f=f'/tmp/book2/{n:03d}.json'
    if os.path.exists(f): continue
    try:
        t=time.time(); os.system(f'pdftoppm -r 200 -f {n} -l {n} -x 461 -y 561 -W 1231 -H 1831 -gray -singlefile -png /tmp/m/book/Data-AI4I-Hackathon.pdf /tmp/fb{g}')
        im=Image.open(f'/tmp/fb{g}.png').convert('RGB'); W,H=im.size; ink=float((np.array(im.convert('L'))<128).mean())
        bl=np.array(im.convert('L'))<128; rs=bl[:,20:-60].sum(1)<3; tbs=tables(im)
        def cutat(y):
            c=[j for j in range(int(y-.12*H),int(y+.12*H)) if rs[max(0,j-4):j+5].all() and not any(a<j<e for a,e,_,_ in tbs)]
            return min(c,key=lambda j:abs(j-y)) if c else int(y)
        cs=[0,cutat(H*.36),cutat(H*.68),H]; s='';lp=False;k=0
        if ink>0.002:
            for a,e in zip(cs,cs[1:]):
                if e-a<30 or (bl[a:e].mean()<0.001): continue
                q,kk=go(im.crop((0,a,W,e)),'OCR:',900); k+=kk
                if looped(q,kk,900): lp=True; q=q[:200]+' [LOOP]'
                s+=q+'\n'
        tb=[]
        for y0,y1,x,w in tbs:
            c=im.crop((0,y0,W,y1)); q,kk=go(c.resize((c.width*3//2,c.height*3//2)),'Table Recognition:',1200); tb.append(dict(box=[y0,y1,x,w],text=q,loop=kk>=1200))
        json.dump(dict(pdf=n,printed=n-15,ink=ink,text=s,looped=lp,tables=tb),open(f,'w'),ensure_ascii=False)
        print('P',n,k,'LOOP' if lp else '','tab',len(tb),round(time.time()-t,1),flush=True)
    except Exception: print('ERR',n,traceback.format_exc()[-500:],flush=True)
print('FB DONE',flush=True)
