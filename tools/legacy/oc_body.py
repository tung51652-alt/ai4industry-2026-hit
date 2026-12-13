import sys,os,time,json,traceback,torch
name,path,g,dt=sys.argv[1],sys.argv[2],sys.argv[3],getattr(torch,sys.argv[4])
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText
C={'t100':('p100',.315,.79),'t137a':('p137',.06,.415),'t137b':('p137',.565,1),'t64':('p64',.564,.93),'t103':('p103',.068,.31),'t157':('p157',.081,.334),'t240':('p240',.081,.3015),'b100':('p100',.07,.29),'b137':('p137',.405,.555),'b189':('p189',.07,.705)}
XI="Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in OTSL format, formulas in the document should be represented using LATEX format, and the parsing should be organized according to the reading order."
def prm(k):
    tb=k[0]=='b'
    if 'Paddle' in name: return 'Table Recognition:' if tb else 'OCR:'
    if 'Xiaomi' in name: return 'Parse the table in the image into OTSL.' if tb else XI
    if 'MiniCPM' in name: return 'Table Recognition:' if tb else 'Text Recognition:'
    if 'Qianfan' in name: return 'Parse this document to Markdown.'
    if 'Light' in name: return None
    return 'Chép lại bảng trong ảnh thành bảng Markdown, đúng từng ô. Chỉ ghi bảng.' if tb else 'Chép lại chính xác toàn bộ chữ trong ảnh, giữ đúng dấu tiếng Việt, không sửa, không thêm. Chỉ ghi nội dung.'
try:
    t=time.time(); kw={}
    pr=AutoProcessor.from_pretrained(path); m=AutoModelForImageTextToText.from_pretrained(path,dtype=dt,device_map='auto' if g=='auto' else {'':int(g)}).eval(); print('LOAD',name,round(time.time()-t),flush=True)
    for dpi in (200,300):
        R={}
        for k,(p,a,b) in C.items():
            im=Image.open(f'/tmp/pg{dpi}/{p}.png').convert('RGB'); w,h=im.size; im=im.crop((0,int(a*h),w,int(b*h)))
            if 'Light' in name and im.width>1540: im=im.resize((1540,int(im.height*1540/im.width)))
            q=prm(k); c=[{'type':'image','image':im}]+([{'type':'text','text':q}] if q else [])
            x=pr.apply_chat_template([{'role':'user','content':c}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',**(dict(enable_thinking=False) if 'Qwen3.5' in name or 'Xiaomi' in name else {})).to(m.device)
            for z in x:
                if torch.is_tensor(x[z]) and x[z].is_floating_point(): x[z]=x[z].to(dt)
            t=time.time()
            with torch.no_grad(): o=m.generate(**x,max_new_tokens=1400,do_sample=False,use_cache=True,max_time=150)
            n=o.shape[1]-x['input_ids'].shape[1]; R[k]=dict(text=pr.decode(o[0][x['input_ids'].shape[1]:],skip_special_tokens=True),s=round(time.time()-t,1),tok=n)
            print('PART',name,dpi,k,n,R[k]['s'],flush=True); json.dump(R,open(f'/tmp/oc/{name}@{dpi}.json','w'),ensure_ascii=False)
except Exception: print('TB',name,traceback.format_exc()[-700:],flush=True)
print('OC DONE',name,flush=True)
