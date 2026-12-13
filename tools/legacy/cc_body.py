import sys,os,json,time,traceback,torch
name,path=sys.argv[1:3]
from PIL import Image
C={'t100':('p100',.315,.79),'t137a':('p137',.06,.415),'t137b':('p137',.565,1),'t64':('p64',.564,.93),'t103':('p103',.068,.31),'t157':('p157',.081,.334),'t240':('p240',.081,.3015),'b100':('p100',.07,.29),'b137':('p137',.405,.555),'b189':('p189',.07,.705)}
W='/tmp/ccout'
try:
    from transformers import AutoModel,AutoModelForCausalLM,AutoProcessor,AutoTokenizer
    if name=='dots.ocr':
        m=AutoModelForCausalLM.from_pretrained(path,attn_implementation='sdpa',torch_dtype=torch.float16,device_map={'':0},trust_remote_code=True).eval(); pr=AutoProcessor.from_pretrained(path,trust_remote_code=True)
        from qwen_vl_utils import process_vision_info
    else:
        tk=AutoTokenizer.from_pretrained(path,trust_remote_code=True); m=AutoModel.from_pretrained(path,trust_remote_code=True,use_safetensors=True,torch_dtype=torch.bfloat16,**({'_attn_implementation':'eager'} if 'Deep' in name else {})).eval().cuda()
    print('LOAD',name,flush=True)
    for dpi in(200,300):
        R={}
        for k,(p,a,b) in C.items():
            im=Image.open(f'/tmp/pg{dpi}/{p}.png').convert('RGB'); w,h=im.size; f=f'{W}/{name}.png'; im.crop((0,int(a*h),w,int(b*h))).save(f); t=time.time()
            if name=='dots.ocr':
                ms=[{'role':'user','content':[{'type':'image','image':f},{'type':'text','text':'Extract the text content from this image.'}]}]
                tx=pr.apply_chat_template(ms,tokenize=False,add_generation_prompt=True); ii,vv=process_vision_info(ms); x=pr(text=[tx],images=ii,videos=vv,padding=True,return_tensors='pt').to('cuda'); x.pop('mm_token_type_ids',None)
                with torch.no_grad(): o=m.generate(**x,max_new_tokens=1400,do_sample=False,max_time=150)
                s=pr.batch_decode(o[:,x['input_ids'].shape[1]:],skip_special_tokens=True)[0]
            elif 'Deep' in name: s=m.infer(tk,prompt='<image>\nFree OCR. ',image_file=f,output_path=W,base_size=1024,image_size=768,crop_mode=True,save_results=False,eval_mode=True)
            else:
                s=m.infer(tk,image_file=f,output_path=W,save_results=False); s=s[0] if isinstance(s,tuple) else s
            R[k]=dict(text=str(s),s=round(time.time()-t,1),tok=0); print('PART',name,dpi,k,len(str(s)),R[k]['s'],flush=True); json.dump(R,open(f'{W}/{name}@{dpi}.json','w'),ensure_ascii=False)
except Exception: print('TB',name,traceback.format_exc()[-900:],flush=True)
print('OC DONE',name,flush=True)
