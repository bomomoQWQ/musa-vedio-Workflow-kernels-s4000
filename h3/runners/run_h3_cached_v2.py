import json,time,gc,functools,torch,torch_musa
from diffusers import AutoencoderKLMiniMaxH3,AutoencoderKLMiniMaxH3Audio,MiniMaxH3Transformer3DModel,MiniMaxH3Scheduler,MiniMaxH3ModularPipeline,ComponentsManager
from transformers import Qwen3VLForConditionalGeneration,AutoTokenizer,Qwen3VLProcessor
from h3_musa_patch_v2 import install_patch
from h3_curve_patch import install_curve_patch,use_curve_table
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
from diffusers import MiniMaxH3Scheduler as _H3Sched

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------
_orig_sched_step=_H3Sched.step
@functools.wraps(_orig_sched_step)
def _sched_step(self,model_output,timestep,sample,**kwargs):
    if torch.is_tensor(model_output): model_output=model_output.to(sample.device)
    return _orig_sched_step(self,model_output,timestep,sample,**kwargs)
_H3Sched.step=_sched_step
install_patch(); install_curve_patch()
_orig_rope_forward=MiniMaxH3RotaryPosEmbed.forward
def _rope_forward(self,position_ids): return _orig_rope_forward(self,position_ids.to(self.inv_freq.device))
MiniMaxH3RotaryPosEmbed.forward=_rope_forward
_orig_h3_forward=MiniMaxH3Transformer3DModel.forward
@functools.wraps(_orig_h3_forward)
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
torch.set_num_threads(15); T0=time.time()
print('load transformer cache',flush=True)
m=MiniMaxH3Transformer3DModel.from_pretrained('models/H3-cache/transformer',torch_dtype=torch.bfloat16)
m=m.to('musa').eval()
if hasattr(m.rope,'inv_freq'): m.rope.inv_freq=m.rope.inv_freq.to('musa')
table=torch.load('models/H3-cache/adaln_t_table.pt',weights_only=True); use_curve_table(m,table); m.time_embedder.to('musa')
for _blk in m.transformer_blocks: _blk.adaln_proj.linear.to(torch.float32)
m.norm_out.linear.to(torch.float32)
print('adaln fp32',flush=True)
print('transformer ready',round(time.time()-T0,1),flush=True)
print('load text cache',flush=True)
te=Qwen3VLForConditionalGeneration.from_pretrained('models/H3-cache/text_encoder',torch_dtype=torch.bfloat16).to('cpu').eval()
print('text ready',round(time.time()-T0,1),flush=True)
vae=AutoencoderKLMiniMaxH3.from_pretrained('models/H3-cache/vae').to('cpu').eval()
_orig_vae_decode=vae.decode
@functools.wraps(_orig_vae_decode)
def _vae_decode(z,*args,**kwargs):
    global m
    if torch.is_tensor(z):
        torch.save(z.detach().cpu(),'h3_latents_v2.pt')
        z=z.to('musa')
    if next(m.parameters()).device.type=='musa':
        m.to('cpu'); torch.musa.empty_cache(); print('transformer offloaded to CPU',flush=True)
    vae.to('musa')
    out=_orig_vae_decode(z,*args,**kwargs)
    vae.to('cpu'); torch.musa.empty_cache()
    def _to_cpu(x):
        if torch.is_tensor(x): return x.to('cpu')
        if hasattr(x,'sample'):
            x.sample=x.sample.to('cpu')
            if hasattr(x,'audio_sample') and torch.is_tensor(x.audio_sample): x.audio_sample=x.audio_sample.to('cpu')
            return x
        if isinstance(x,tuple): return tuple(_to_cpu(v) for v in x)
        if isinstance(x,list): return [_to_cpu(v) for v in x]
        if isinstance(x,dict): return {k:_to_cpu(v) for k,v in x.items()}
        return x
    out=_to_cpu(out)
    print('vae decode done',flush=True)
    return out
vae.decode=_vae_decode
av=AutoencoderKLMiniMaxH3Audio.from_pretrained('models/H3-cache/audio_vae').eval()
sched=MiniMaxH3Scheduler.from_pretrained('models/MiniMax-H3',subfolder='scheduler')
asched=MiniMaxH3Scheduler.from_pretrained('models/MiniMax-H3',subfolder='audio_scheduler')
tok=AutoTokenizer.from_pretrained('models/MiniMax-H3/processor'); proc=Qwen3VLProcessor.from_pretrained('models/MiniMax-H3/processor')
manager=ComponentsManager()
for n,o in [('transformer',m),('text_encoder',te),('vae',vae),('audio_vae',av)]: manager.add(n,o)
pipe=MiniMaxH3ModularPipeline.from_pretrained('models/MiniMax-H3',workflow='t2va',components_manager=manager)
pipe.update_components(transformer=m,text_encoder=te,vae=vae,audio_vae=av,scheduler=sched,audio_scheduler=asched,tokenizer=tok,processor=proc)
manager.disable_auto_cpu_offload()
print('pipeline ready',round(time.time()-T0,1),flush=True)
prompt='A vast ancient Chinese star chart in deep space, gold stars, concentric astronomical rings, red and jade accents, cinematic, slow camera orbit. No people, no text, no logo, no watermark.'
print('generate',flush=True)
res=pipe(prompt=prompt,num_frames=124,height=544,width=960,num_inference_steps=2,generator=torch.Generator(device='cpu').manual_seed(42),output=['videos','audio','sampling_rate'])
print('DONE',type(res),flush=True)
print('H3_CACHED_PIPELINE_OK',flush=True)
torch.save(res,'h3_smoke_v2.pt')
print('saved result',flush=True)
