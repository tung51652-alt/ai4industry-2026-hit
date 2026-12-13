import base64,gzip
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
d=base64.b64encode(gzip.compress((ROOT/'ocr/book_ghep.jsonl').read_bytes())).decode()
b=(HERE/'bench_body.py').read_text().replace('/tmp/book_out','/tmp/book3').replace("R='/tmp/bench'","R='/tmp/bench5'").replace('max_new_tokens=320','max_new_tokens=512')
i=b.index("run('none',None,0)")
b=b[:i]+'''# save retrieved context for llama.cpp test
def ctx(ret,k): return [[T[j] for j in rk(S[ret])[n][:k]] for n in range(len(Q))]
json.dump(dict(Q=Q,ctx={f'{r}_k{k}':ctx(r,k) for r,k in(('bm25+e5',2),('bm25+e5',4),('bm25+vnemb',4),('bm25+e5+rerank',4))}),open('/tmp/ctx.json','w'),ensure_ascii=False); print('CTX SAVED',flush=True)
num=lambda s:bool(re.search(r'\\d',s)) and bool(re.search(r'bao nhiêu|tính|mấy|tối đa|tối thiểu|bằng',s.lower()))
for q in Q: G[q['id']]['calcq']=num(q['question']) or G[q['id']]['type']=='tinh_toan'
sub=lambda g:g['calcq']
for r,k in(('bm25+e5',2),('bm25+e5',4),('bm25+vnemb',4)): run(f'{r}_k{k}',r,k)
for r,k in(('bm25+e5+rerank',4),('bm25+vnemb',4),('bm25+e5',4),('bm25+e5',2)): run(f'cotsub_{r}_k{k}',r,k,'cot',sub)
print('BENCH DONE',flush=True)
'''
compile(b,'b5','exec'); (HERE/'bench5_body.py').write_text(b)
open('n9.py','w').write(f'''import subprocess,base64,gzip,json,os
os.makedirs('/tmp/book3',exist_ok=True)
for l in gzip.decompress(base64.b64decode("{d}")).decode().splitlines(): open('/tmp/book3/%03d.json'%json.loads(l)['pdf'],'w').write(l)
print('book',len(os.listdir('/tmp/book3')))
open('/tmp/bench5.py','w').write({b!r})
open('/tmp/c5.sh','w').write("""cd /tmp; mkdir -p m; A=/kaggle/input/datasets/hittungtran/ai4i-models
for p in multilingual-e5-small Vietnamese_Reranker Vietnamese_Embedding Qwen3.5-4B; do cp -r $A/$p m/; done; echo COPY DONE
python bench5.py Qwen3.5-4B 1 > b5.log 2>&1; echo C5 DONE
""")
open('/tmp/lc.sh','w').write("""cd /tmp; git clone -q --depth 1 https://github.com/ggml-org/llama.cpp lc && cd lc && git rev-parse HEAD
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DCMAKE_CUDA_ARCHITECTURES=75 > /tmp/cm.log 2>&1 || echo CMAKE FAIL
cmake --build build -j3 --target llama-server > /tmp/build.log 2>&1 && echo BUILD OK || echo BUILD FAIL
python -c "
from huggingface_hub import HfApi
i=HfApi().model_info('ggml-org/Qwen3.5-4B-GGUF',files_metadata=True); print(i.sha,[(f.rfilename,f.size) for f in i.siblings])
i=HfApi().model_info('unsloth/Qwen3.5-4B-GGUF',files_metadata=True); print(i.sha,[(f.rfilename,f.size) for f in i.siblings if 'Q4_K_M' in f.rfilename or 'Q8_0' in f.rfilename])
"; echo LC DONE
""")
subprocess.Popen('nohup setsid bash /tmp/c5.sh > /tmp/c5.log 2>&1 &',shell=True)
subprocess.Popen('nohup setsid bash /tmp/lc.sh > /tmp/lc.log 2>&1 &',shell=True); print('started')
''')
