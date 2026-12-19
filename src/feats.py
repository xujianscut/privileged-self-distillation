"""privsd step 2 eval, part 2: decode rollouts (and GT) with Wan VAE, extract DINOv2 / CLIP features + latent stats.
usage: feats.py --data latents60 --list heldout.txt --gen gen_dir --out feats_dir [--real]"""
import os, sys, json, argparse, numpy as np, torch
p = argparse.ArgumentParser()
p.add_argument('--data', required=True); p.add_argument('--list', required=True)
p.add_argument('--gen', default=''); p.add_argument('--out', required=True); p.add_argument('--real', action='store_true')
p.add_argument('--T', type=int, default=60); p.add_argument('--every', type=int, default=8)
a = p.parse_args()
REPO = os.environ.get('OPSDV', os.path.abspath('OPSD-V')); sys.path.insert(0, REPO)
from utils.wan_wrapper import WanVAEWrapper
from transformers import AutoModel, AutoImageProcessor, CLIPModel, CLIPProcessor
dev = torch.device('cuda'); torch.set_grad_enabled(False)
vae = WanVAEWrapper(model_root=os.path.join(REPO, 'checkpoints/Wan2.1-T2V-1.3B')).to(dev).eval()
dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval(); dproc = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
clip = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').to(dev).eval(); cproc = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')
os.makedirs(a.out, exist_ok=True)

def frames_feats(lat):            # lat [T,16,60,104] -> pixel frames subsampled
    with torch.autocast('cuda', dtype=torch.bfloat16):
        px = vae.decode_to_pixel(lat[None].to(dev, torch.bfloat16))[0]      # [F,3,H,W] in [-1,1]
    F = px.shape[0]; idx = list(range(0, F, a.every))
    imgs = ((px[idx].float() + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    di = dproc(images=list(imgs), return_tensors='pt').to(dev)
    df = dino(**di).last_hidden_state[:, 0].float()
    ci = cproc(images=list(imgs), return_tensors='pt').to(dev)
    cf = clip.get_image_features(**ci).float()
    return np.array(idx), F, df.cpu().numpy(), cf.cpu().numpy()

for f in [l.strip() for l in open(a.list) if l.strip()]:
    dst = os.path.join(a.out, f.replace('.pt', '.npz'))
    if os.path.exists(dst): continue
    d = torch.load(os.path.join(a.data, f), map_location='cpu')
    tok = cproc(text=[d['prompt']], return_tensors='pt', truncation=True, max_length=77, padding=True).to(dev)
    tf = clip.get_text_features(**tok).float().cpu().numpy()
    if a.real:
        Z = d['latent'][None, :a.T]
    else:
        Z = torch.load(os.path.join(a.gen, f), map_location='cpu')['latents'][:, :a.T]
    out = dict(text=tf)
    D, C = [], []
    for s in range(Z.shape[0]):
        idx, F, df, cf = frames_feats(Z[s]); D.append(df); C.append(cf)
    out.update(idx=idx, F=F, dino=np.stack(D), clip=np.stack(C))
    Zf = Z.float()
    out['motion'] = (Zf[:, 1:] - Zf[:, :-1]).pow(2).mean((2, 3, 4)).sqrt().numpy()       # [S, T-1]
    if Z.shape[0] > 1:
        S = Z.shape[0]; pd = []
        for i in range(S):
            for j in range(i + 1, S):
                pd.append((Zf[i] - Zf[j]).pow(2).mean((1, 2, 3)).sqrt().numpy())          # [T]
        out['div'] = np.stack(pd)
    np.savez(dst, **out); print(f, flush=True)
print('FEATS_DONE')
