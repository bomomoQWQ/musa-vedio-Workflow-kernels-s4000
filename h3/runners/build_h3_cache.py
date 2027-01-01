import json,time,gc,torch
from safetensors import safe_open
from diffusers import AutoencoderKLMiniMaxH3,AutoencoderKLMiniMaxH3Audio,MiniMaxH3Transformer3DModel
from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
from h3_convert import convert_state,dequant_int8_tensorwise
from h3_curve_patch import use_curve_table
from convert_minimax_h3_to_diffusers import convert_video_vae_key

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------
torch.set_num_threads(15); torch.set_default_dtype(torch.bfloat16)
T0=time.time(); base='models/H3-cache'; import os; os.makedirs(base,exist_ok=True)
print('transformer',flush=True)
with safe_open('models/MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors',framework='pt',device='cpu') as t:
    state=convert_state(t,list(t.keys())); table=t.get_tensor('adaln_t_table')
m=MiniMaxH3Transformer3DModel(num_layers=50,time_embed_dim=8)
m.load_state_dict(state,strict=False); del state; gc.collect()
m.save_pretrained(base+'/transformer'); print('saved transformer',round(time.time()-T0,1),flush=True)
m=None; gc.collect()
print('text',flush=True)
cfg=Qwen3VLConfig.from_dict(json.load(open('models/MiniMax-H3/text_encoder/config.json'))); cfg.text_config.num_hidden_layers=51
with torch.device('meta'): te=Qwen3VLForConditionalGeneration(cfg)
te=te.to_empty(device='cpu'); st={}
with safe_open('models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors',framework='pt',device='cpu') as t:
    keys=list(t.keys())
    for k in keys:
        if k.endswith('.comfy_quant') or k.endswith('.weight_scale'): continue
        w=t.get_tensor(k)
        if k.endswith('.weight') and (k[:-7]+'.comfy_quant') in keys:
            c=json.loads(bytes(t.get_tensor(k[:-7]+'.comfy_quant').tolist()).decode())
            w=dequant_int8_tensorwise(w,t.get_tensor(k[:-7]+'.weight_scale'),bool(c.get('convrot',True)),int(c.get('convrot_groupsize',256)))
        if k.startswith('model.layers.'): tk='model.language_model.'+k[len('model.'):]
        elif k.startswith('model.embed_tokens'): tk='model.language_model.'+k[len('model.'):]
        elif k.startswith('visual.'): tk='model.'+k
        else: tk=k
        st[tk]=w
te.load_state_dict(st,strict=False); del st; gc.collect()
te.save_pretrained(base+'/text_encoder'); print('saved text',round(time.time()-T0,1),flush=True)
te=None; gc.collect()
print('vae',flush=True)
vc=json.load(open('models/MiniMax-H3/vae/config.json')); vc.pop('_class_name',None); vc.pop('_diffusers_version',None)
v=AutoencoderKLMiniMaxH3.from_config(vc); vs={}
with safe_open('models/MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors',framework='pt',device='cpu') as t:
    keys=list(t.keys())
    for k in keys:
        if k.endswith('.comfy_quant') or k.endswith('.weight_scale'): continue
        w=t.get_tensor(k)
        if k.endswith('.weight') and (k[:-7]+'.comfy_quant') in keys:
            w=dequant_int8_tensorwise(w,t.get_tensor(k[:-7]+'.weight_scale'),True,256)
        for tk,tv in convert_video_vae_key(k,w,vc): vs[tk]=tv
v.load_state_dict(vs,strict=False); del vs; gc.collect(); v.save_pretrained(base+'/vae'); print('saved vae',round(time.time()-T0,1),flush=True)
v=None; gc.collect()
print('audio',flush=True)
ac=json.load(open('models/MiniMax-H3/audio_vae/config.json')); ac.pop('_class_name',None); ac.pop('_diffusers_version',None)
a=AutoencoderKLMiniMaxH3Audio.from_config(ac); ast={}
with safe_open('models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors',framework='pt',device='cpu') as t:
    for k in t.keys(): ast[k]=t.get_tensor(k)
a.load_state_dict(ast,strict=False); del ast; gc.collect(); a.save_pretrained(base+'/audio_vae'); print('saved audio',round(time.time()-T0,1),flush=True)
print('H3_CACHE_OK',flush=True)
