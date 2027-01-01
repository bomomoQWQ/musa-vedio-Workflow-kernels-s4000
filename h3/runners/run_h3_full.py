import json,time,gc,torch,torch_musa
from safetensors import safe_open
from diffusers import AutoencoderKLMiniMaxH3,AutoencoderKLMiniMaxH3Audio,MiniMaxH3Transformer3DModel,MiniMaxH3Scheduler,MiniMaxH3ModularPipeline,ComponentsManager
from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration,AutoTokenizer,Qwen3VLProcessor
from h3_convert import convert_state,dequant_int8_tensorwise
from h3_w6a8_dequant import read_comfy_config
from h3_musa_patch import install_patch
from h3_curve_patch import install_curve_patch,use_curve_table
from convert_minimax_h3_to_diffusers import convert_video_vae_key
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
_orig_rope_forward=MiniMaxH3RotaryPosEmbed.forward
def _rope_forward(self,position_ids):
    return _orig_rope_forward(self,position_ids.to(self.inv_freq.device))
MiniMaxH3RotaryPosEmbed.forward=_rope_forward
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------
_orig_h3_forward=MiniMaxH3Transformer3DModel.forward
def _h3_forward(self,*args,**kwargs):
    dev=next(self.parameters()).device
    args=tuple(a.to(dev) if torch.is_tensor(a) else a for a in args)
    kwargs={k:(v.to(dev) if torch.is_tensor(v) else v) for k,v in kwargs.items()}
    out=_orig_h3_forward(self,*args,**kwargs)
    if hasattr(out,'sample'):
        out.sample=out.sample.to('cpu')
        if hasattr(out,'audio_sample') and torch.is_tensor(out.audio_sample): out.audio_sample=out.audio_sample.to('cpu')
    return out
MiniMaxH3Transformer3DModel.forward=_h3_forward
install_patch(); install_curve_patch()
torch.set_num_threads(15)
T0=time.time()
print('build transformer',flush=True)
torch.set_default_dtype(torch.bfloat16)
with safe_open('models/MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors',framework='pt',device='cpu') as t:
    state=convert_state(t,list(t.keys())); table=t.get_tensor('adaln_t_table')
model=MiniMaxH3Transformer3DModel(num_layers=50,time_embed_dim=8)
missing,unexpected=model.load_state_dict(state,strict=False); del state; gc.collect()
print('transformer missing',len(missing),flush=True)
use_curve_table(model,table)
model=model.to('musa').eval()
if hasattr(model,'rope') and hasattr(model.rope,'inv_freq'):
    model.rope.inv_freq=model.rope.inv_freq.to('musa')
print('rope device',model.rope.inv_freq.device,flush=True)
print('transformer ready',round(time.time()-T0,1),flush=True)
print('build text',flush=True)
cfg=Qwen3VLConfig.from_dict(json.load(open('models/MiniMax-H3/text_encoder/config.json'))); cfg.text_config.num_hidden_layers=51
with torch.device('meta'):
    te=Qwen3VLForConditionalGeneration(cfg)
te=te.to_empty(device='cpu')
st={}
with safe_open('models/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors',framework='pt',device='cpu') as t:
    keys=list(t.keys())
    for k in keys:
        if k.endswith('.comfy_quant') or k.endswith('.weight_scale'): continue
        w=t.get_tensor(k)
        if k.endswith('.weight') and (k[:-7]+'.comfy_quant') in keys:
            c=json.loads(bytes(t.get_tensor(k[:-7]+'.comfy_quant').tolist()).decode())
            assert c['format']=='int8_tensorwise',c
            w=dequant_int8_tensorwise(w,t.get_tensor(k[:-7]+'.weight_scale'),bool(c.get('convrot',True)),int(c.get('convrot_groupsize',256)))
        if k.startswith('model.layers.'): tk='model.language_model.'+k[len('model.'):]
        elif k.startswith('model.embed_tokens'): tk='model.language_model.'+k[len('model.'):]
        elif k.startswith('visual.'): tk='model.'+k
        else: tk=k
        st[tk]=w
missing,unexpected=te.load_state_dict(st,strict=False); del st; gc.collect()
print('text missing',len(missing),'unexpected',len(unexpected),'ready',round(time.time()-T0,1),flush=True)
te=te.to('cpu').eval()
print('build vae',flush=True)
vcfg=json.load(open('models/MiniMax-H3/vae/config.json')); vcfg.pop('_class_name',None); vcfg.pop('_diffusers_version',None)
vae=AutoencoderKLMiniMaxH3.from_config(vcfg); vs={}
with safe_open('models/MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors',framework='pt',device='cpu') as t:
    keys=list(t.keys())
    for k in keys:
        if k.endswith('.comfy_quant') or k.endswith('.weight_scale'): continue
        w=t.get_tensor(k)
        if k.endswith('.weight') and (k[:-7]+'.comfy_quant') in keys:
            c=json.loads(bytes(t.get_tensor(k[:-7]+'.comfy_quant').tolist()).decode())
            w=dequant_int8_tensorwise(w,t.get_tensor(k[:-7]+'.weight_scale'),True,256)
        for tk,tv in convert_video_vae_key(k,w,vcfg): vs[tk]=tv
vmissing,vunexpected=vae.load_state_dict(vs,strict=False); del vs; gc.collect()
print('vae missing',len(vmissing),flush=True); vae=vae.to('cpu').eval()
print('build audio vae',flush=True)
acfg=json.load(open('models/MiniMax-H3/audio_vae/config.json')); acfg.pop('_class_name',None); acfg.pop('_diffusers_version',None)
av=AutoencoderKLMiniMaxH3Audio.from_config(acfg); ast={}
with safe_open('models/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors',framework='pt',device='cpu') as t:
    for k in t.keys(): ast[k]=t.get_tensor(k)
am,au=av.load_state_dict(ast,strict=False); del ast; gc.collect(); av=av.eval()
print('audio vae missing',len(am),flush=True)
print('build pipeline',flush=True)
manager=ComponentsManager()
for name,obj in [('transformer',model),('text_encoder',te),('vae',vae),('audio_vae',av)]:
    manager.add(name,obj)
sched=MiniMaxH3Scheduler.from_pretrained('models/MiniMax-H3',subfolder='scheduler')
asched=MiniMaxH3Scheduler.from_pretrained('models/MiniMax-H3',subfolder='audio_scheduler')
tok=AutoTokenizer.from_pretrained('models/MiniMax-H3/processor')
proc=Qwen3VLProcessor.from_pretrained('models/MiniMax-H3/processor')
pipe=MiniMaxH3ModularPipeline.from_pretrained('models/MiniMax-H3',workflow='t2va',components_manager=manager)
pipe.update_components(transformer=model,text_encoder=te,vae=vae,audio_vae=av,scheduler=sched,audio_scheduler=asched,tokenizer=tok,processor=proc)
manager.disable_auto_cpu_offload()
print('pipeline ready',round(time.time()-T0,1),flush=True)
print('doc',str(pipe.doc)[:1000],flush=True)
prompt='A vast ancient Chinese star chart in deep space, gold stars, concentric astronomical rings, red and jade accents, cinematic, slow camera orbit. No people, no text, no logo, no watermark.'
print('generate',flush=True)
res=pipe(prompt=prompt,num_frames=124,height=960,width=544,num_inference_steps=8,generator=torch.Generator(device='cpu').manual_seed(42),output=['videos','audio','sampling_rate'])
print('done',type(res),flush=True)
print('keys',res.keys() if hasattr(res,'keys') else '?',flush=True)
try:
    print('video',tuple(res['videos'][0].shape),'audio',tuple(res['audio'][0].shape),flush=True)
except Exception as e: print('reserr',e,flush=True)
print('H3_FULL_PIPELINE_OK',flush=True)
