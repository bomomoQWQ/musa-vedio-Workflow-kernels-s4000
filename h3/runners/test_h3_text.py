import json,time,gc,torch
from safetensors import safe_open
from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration,AutoTokenizer
from h3_convert import dequant_int8_tensorwise

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------
print('cfg',flush=True)
cfgjson=json.load(open('models/MiniMax-H3/text_encoder/config.json'))
cfg=Qwen3VLConfig.from_dict(cfgjson)
cfg.text_config.num_hidden_layers=51
torch.set_default_dtype(torch.bfloat16)
print('model init',flush=True)
model=Qwen3VLForConditionalGeneration(cfg)
print('load weights',flush=True)
f='models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
state={}
with safe_open(f,framework='pt',device='cpu') as t:
    keys=list(t.keys())
    for k in keys:
        if k.endswith('.comfy_quant') or k.endswith('.weight_scale'): continue
        w=t.get_tensor(k)
        if k.endswith('.weight') and (k[:-7]+'.comfy_quant') in keys:
            c=json.loads(bytes(t.get_tensor(k[:-7]+'.comfy_quant').tolist()).decode())
            assert c['format']=='int8_tensorwise',c
            w=dequant_int8_tensorwise(w,t.get_tensor(k[:-7]+'.weight_scale'),bool(c.get('convrot',True)),int(c.get('convrot_groupsize',256)))
        if k.startswith('model.layers.'):
            tk='model.language_model.'+k[len('model.'):]
        elif k.startswith('model.embed_tokens'):
            tk='model.language_model.'+k[len('model.'):]
        elif k.startswith('visual.'):
            tk='model.'+k
        else:
            tk=k
        state[tk]=w
print('state',len(state),flush=True)
missing,unexpected=model.load_state_dict(state,strict=False); del state; gc.collect()
print('missing',len(missing),missing[:8],flush=True)
print('unexpected',len(unexpected),unexpected[:8],flush=True)
model=model.to('cpu').eval()
tok=AutoTokenizer.from_pretrained('models/MiniMax-H3/processor')
ids=tok('A vast ancient Chinese star chart in deep space, gold stars, slow camera move. No people, no text, no logos.',return_tensors='pt').input_ids
print('ids',ids.shape,flush=True)
with torch.no_grad():
    out=model(input_ids=ids,output_hidden_states=True)
hs=out.hidden_states[50]
print('hidden50',tuple(hs.shape),'finite',bool(torch.isfinite(hs).all()),'max',float(hs.abs().max()),flush=True)
print('H3_TEXT_OK',flush=True)
