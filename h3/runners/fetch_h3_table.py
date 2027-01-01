import requests,struct,json,torch

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------
u='https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors'
r=requests.get(u,headers={'Range':'bytes=0-7'},timeout=60); print('range',r.status_code,r.headers.get('Content-Range'),len(r.content),flush=True)
if r.status_code not in (200,206) or len(r.content)<8: raise SystemExit('no range')
if r.status_code==200: print('server ignored range'); raise SystemExit('no range support')
hlen=struct.unpack('<Q',r.content[:8])[0]; print('header len',hlen,flush=True)
r=requests.get(u,headers={'Range':f'bytes=0-{hlen+7}'},timeout=120); print('hdr',r.status_code,len(r.content),flush=True)
hdr=json.loads(r.content[8:8+hlen]); e=hdr['adaln_t_table']; print(e,flush=True)
s,e2=e['data_offsets']; off=8+hlen+s; n=e2-s
r=requests.get(u,headers={'Range':f'bytes={off}-{off+n-1}'},timeout=120); print('data',r.status_code,len(r.content),flush=True)
raw=r.content
t=torch.frombuffer(bytearray(raw),dtype=torch.float32).view(1025,8)
torch.save(t,'models/H3-cache/adaln_t_table.pt'); print('saved',t.shape,float(t.abs().max()),flush=True)
