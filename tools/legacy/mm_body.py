import sys,time,torch,os,json,traceback,re
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText
name,path,g,dt=sys.argv[1],sys.argv[2],int(sys.argv[3]),getattr(torch,sys.argv[4])
C={'t100':('p100',.315,.79),'t137a':('p137',.06,.415),'t137b':('p137',.565,1),'b100':('p100',.07,.29),'b137':('p137',.405,.555),'b189':('p189',.07,.705)}
def prm(k):
    tb=k[0]=='b'
    if 'Paddle' in name: return 'Table Recognition:' if tb else 'OCR:'
    if 'GLM' in name: return 'Table Recognition:' if tb else 'Text Recognition:'
    if 'Light' in name: return None
    if 'DeepSeek' in name: return 'Free OCR.'
    return 'Chép lại bảng trong ảnh thành bảng Markdown, đúng từng ô. Chỉ ghi bảng.' if tb else 'Chép lại chính xác toàn bộ chữ trong ảnh, giữ đúng dấu tiếng Việt, không sửa, không thêm. Chỉ ghi nội dung.'
try:
    t=time.time(); pr=AutoProcessor.from_pretrained(path); m=AutoModelForImageTextToText.from_pretrained(path,dtype=dt,device_map={'':g}).eval(); print('LOAD',name,round(time.time()-t),flush=True)
    R={}
    for k,(p,a,b) in C.items():
        im=Image.open(f'/tmp/pg/{p}.png').convert('RGB'); w,h=im.size; im=im.crop((0,int(a*h),w,int(b*h)))
        q=prm(k); c=[{'type':'image','image':im}]+([{'type':'text','text':q}] if q else [])
        kw=dict(enable_thinking=False) if 'Qwen3.5' in name else {}
        x=pr.apply_chat_template([{'role':'user','content':c}],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',**kw).to(m.device)
        for z in x:
            if x[z].is_floating_point(): x[z]=x[z].to(dt)
        t=time.time()
        with torch.no_grad(): o=m.generate(**x,max_new_tokens=1400,do_sample=False,use_cache=True,max_time=120)
        R[k]=dict(text=pr.decode(o[0][x['input_ids'].shape[1]:],skip_special_tokens=True),s=round(time.time()-t,1),tok=o.shape[1]-x['input_ids'].shape[1])
        print('PART',name,k,R[k]['tok'],R[k]['s'],flush=True)
        json.dump(R,open(f'/tmp/mm_{name}.json','w'),ensure_ascii=False)
except Exception: print(traceback.format_exc()[-900:],flush=True)
print('MM DONE',name,flush=True)
