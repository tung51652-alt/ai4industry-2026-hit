import sys,json,uuid,time,requests,websocket
U=open(__file__.rsplit('/',1)[0]+'/url.txt').read().strip()
code=open(sys.argv[1]).read(); limit=float(sys.argv[2]) if len(sys.argv)>2 else 100
kid=requests.get(U+'/api/kernels',timeout=30).json()[0]['id']
s=uuid.uuid4().hex; mid=uuid.uuid4().hex
ws=websocket.create_connection(U.replace('https','wss',1)+f'/api/kernels/{kid}/channels?session_id={s}',timeout=30)
ws.send(json.dumps(dict(header=dict(msg_id=mid,username='u',session=s,msg_type='execute_request',version='5.3',date=''),parent_header={},metadata={},channel='shell',content=dict(code=code,silent=False,store_history=False,user_expressions={},allow_stdin=False))))
t=time.time()
while time.time()-t<limit:
    try: m=json.loads(ws.recv())
    except websocket.WebSocketTimeoutException: continue
    if m['parent_header'].get('msg_id')!=mid: continue
    k,c=m['msg_type'],m['content']
    if k=='stream': print(c['text'],end='')
    elif k=='error': print('\n'.join(c['traceback'])[-2000:])
    elif k=='execute_result': print(c['data'].get('text/plain'))
    elif k=='status' and c['execution_state']=='idle': break
else: print('LOCAL TIMEOUT')
