import torch,torch_musa,time,os,subprocess,numpy as np
from PIL import Image
from diffusers import AutoencoderKLMiniMaxH3

# --- h3 layout: modules import each other by bare name -------------------
import os as _os
import sys as _sys
_H3 = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in (_H3, _os.path.join(_H3, 'kernels'), _os.path.join(_H3, 'patches'),
           _os.path.join(_H3, 'runners'), _os.path.join(_H3, 'bench')):
    if _os.path.isdir(_d) and _d not in _sys.path:
        _sys.path.insert(0, _d)
# ---------------------------------------------------------------------------
z=torch.load('h3_latents_first.pt',weights_only=True)
print('latent',tuple(z.shape),z.dtype,z.device,flush=True)
vae=AutoencoderKLMiniMaxH3.from_pretrained('models/H3-cache/vae').to('musa').eval()
z=z.to('musa',dtype=torch.bfloat16)
t0=time.time()
with torch.no_grad(): out=vae.decode(z,return_dict=False)[0]
torch.musa.synchronize(); print('decoded',tuple(out.shape),round(time.time()-t0,1),flush=True)
out=out.cpu().float()
mean=torch.tensor((0.485,0.456,0.406)).view(1,3,1,1,1)
std=torch.tensor((0.229,0.224,0.225)).view(1,3,1,1,1)
video=(out*std+mean).clamp(0,1)
print('video',tuple(video.shape),'finite',bool(torch.isfinite(video).all()),'range',float(video.min()),float(video.max()),flush=True)
# [B,C,T,H,W] -> uint8 [T,H,W,C]
frames=(video[0].permute(1,2,3,0)*255).round().to(torch.uint8).numpy()
print('frames',frames.shape,flush=True)
np.save('h3_first_frames.npy',frames)
T,H,W,C=frames.shape
open('h3_first_frames.rgb','wb').write(frames.tobytes())
subprocess.run(['ffmpeg','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','24','-i','h3_first_frames.rgb','-c:v','libx264','-pix_fmt','yuv420p','h3_first_test.mp4'],check=True)
Image.fromarray(frames[0]).save('h3_first_frame.png')
Image.fromarray(frames[len(frames)//2]).save('h3_mid_frame.png')
Image.fromarray(np.concatenate(frames[::max(1,len(frames)//6)][:6],axis=1)).save('h3_first_contact.png')
print('H3_FIRST_VIDEO_OK',flush=True)
