"""Step 2 data: mp4 -> 237 frames @16fps, 480x832 center crop -> Wan VAE latent [60,16,60,104] + umT5 prompt embeds.
usage: prep2.py manifest.json outdir shard nshard"""
import os, sys, json, numpy as np, torch, av
from PIL import Image
REPO = os.environ.get('OPSDV', os.path.abspath('OPSD-V')); sys.path.insert(0, REPO)
from utils.wan_wrapper import WanVAEWrapper, WanTextEncoder
man = json.load(open(sys.argv[1])); out = sys.argv[2]; shard, nsh = int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
NF, H, W, NL = 237, 480, 832, 60
cwd = os.getcwd(); os.chdir(REPO)
vae = WanVAEWrapper(model_root=os.path.join(REPO, 'checkpoints/Wan2.1-T2V-1.3B')).cuda().eval()
te = WanTextEncoder(model_root=os.path.join(REPO, 'checkpoints/Wan2.1-T2V-1.3B')) if 'model_root' in WanTextEncoder.__init__.__code__.co_varnames else WanTextEncoder()
te = te.cuda().to(torch.bfloat16).eval()
os.chdir(cwd)
for i, e in enumerate(man):
    if i % nsh != shard: continue
    dst = os.path.join(out, f'{i:03d}.pt')
    if os.path.exists(dst): continue
    try:
        c = av.open(e['video']); s = c.streams.video[0]
        frames, times = [], []
        for fr in c.decode(s):
            frames.append(fr.to_ndarray(format='rgb24')); times.append(float(fr.pts * s.time_base))
        times = np.array(times) - times[0]
        tgt = np.arange(NF) / 16.0
        if times[-1] < tgt[-1]:
            print('too short', i, times[-1], flush=True); continue
        idx = [int(np.argmin(np.abs(times - x))) for x in tgt]
        proc = []
        for j in idx:
            im = Image.fromarray(frames[j]); sc = max(H / im.height, W / im.width)
            im = im.resize((round(im.width * sc), round(im.height * sc)), Image.Resampling.LANCZOS)
            l, t = (im.width - W) // 2, (im.height - H) // 2
            proc.append(np.asarray(im.crop((l, t, l + W, t + H))))
        del frames
        v = torch.from_numpy(np.stack(proc)).permute(3, 0, 1, 2).float() / 127.5 - 1
        with torch.no_grad():
            lat = vae.encode_to_latent(v[None].cuda())[0].to(torch.bfloat16).cpu()
            emb = te(text_prompts=[e['prompt']])['prompt_embeds'][0].to(torch.bfloat16).cpu()
        assert lat.shape == (NL, 16, 60, 104), lat.shape
        torch.save(dict(latent=lat, prompt=e['prompt'], prompt_embeds=emb, src=e['video']), dst)
        print(i, lat.shape, emb.shape, e['prompt'][:60], flush=True)
    except Exception as ex:
        print('fail', i, repr(ex), flush=True)
print('done shard', shard)
