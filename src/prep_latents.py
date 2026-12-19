"""mp4 -> 117 frames @16fps, 480x832 center crop, [-1,1] -> Wan VAE latent [30,16,60,104]."""
import os, sys, json, numpy as np, torch, av
from PIL import Image
REPO = os.environ.get('OPSDV', os.path.abspath('OPSD-V')); sys.path.insert(0, REPO)
from utils.wan_wrapper import WanVAEWrapper
man = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
NF, H, W = 117, 480, 832
vae = WanVAEWrapper(model_root=os.path.join(REPO, 'checkpoints/Wan2.1-T2V-1.3B')).cuda().eval()
k = 0
for e in man:
    c = av.open(e['video']); s = c.streams.video[0]
    frames, times = [], []
    for fr in c.decode(s):
        frames.append(fr.to_ndarray(format='rgb24')); times.append(float(fr.pts * s.time_base))
    times = np.array(times) - times[0]
    tgt = np.arange(NF) / 16.0
    if times[-1] < tgt[-1]:
        print('too short', e['video'], times[-1]); continue
    idx = [int(np.argmin(np.abs(times - x))) for x in tgt]
    proc = []
    for i in idx:
        im = Image.fromarray(frames[i]); sc = max(H / im.height, W / im.width)
        im = im.resize((round(im.width * sc), round(im.height * sc)), Image.Resampling.LANCZOS)
        l, t = (im.width - W) // 2, (im.height - H) // 2
        proc.append(np.asarray(im.crop((l, t, l + W, t + H))))
    v = torch.from_numpy(np.stack(proc)).permute(3, 0, 1, 2).float() / 127.5 - 1   # C,T,H,W
    with torch.no_grad():
        lat = vae.encode_to_latent(v[None].cuda())[0].to(torch.bfloat16).cpu()       # T,16,60,104
    assert lat.shape == (30, 16, 60, 104), lat.shape
    torch.save(dict(latent=lat, prompt=e['prompt']), os.path.join(out, f'{k:03d}.pt')); k += 1
    print(k, lat.shape, e['prompt'][:80], flush=True)
print('done', k)
