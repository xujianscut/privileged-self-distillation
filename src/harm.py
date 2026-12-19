"""privsd step 4: does history forgetting hurt prediction of real continuations? (plan.md step 4)"""
import os, sys, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument('--data', required=True); p.add_argument('--lists', required=True); p.add_argument('--out', required=True)
p.add_argument('--lora_path', default=''); p.add_argument('--seeds', type=int, default=3)
p.add_argument('--c0', type=int, default=5); p.add_argument('--c1', type=int, default=18)
p.add_argument('--n', type=int, default=0)
a = p.parse_args()
a.data, a.out = os.path.abspath(a.data), os.path.abspath(a.out); lists = [os.path.abspath(x) for x in a.lists.split(',')]
if a.lora_path: a.lora_path = os.path.abspath(a.lora_path)
import pcommon as P
dev = torch.device('cuda'); torch.set_grad_enabled(False)
ls = torch.load(a.lora_path, map_location='cpu')['generator_lora'] if a.lora_path else None
cfg, m, sm = P.build(dev, lora=bool(a.lora_path), lora_state=ls)
gen = m.generator.eval(); B = int(sm.num_frame_per_block); steps = list(sm.inference_pipeline.denoising_step_list); FSL = sm.frame_seq_length
files = [l.strip() for L in lists for l in open(L) if l.strip()]
files = sorted(set(files))
if a.n: files = files[:a.n]
def predict(chunks, cond, c, seeds):
    """chunks: list of [1,B,...] clean context chunks for positions 0..c-1. returns [S,B,16,60,104] samples of chunk c"""
    sm.reset_state()
    gen.model.local_attn_size = int(sm.inference_pipeline.local_attn_size)
    sm.inference_pipeline._set_all_modules_max_attention_size(int(sm.inference_pipeline.local_attn_size))
    kv = sm._build_empty_kv_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
    ca = sm._build_empty_crossattn_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
    sm._set_empty_cache_global_start([kv], 0); sm._prepare_relative_sink_mode(kv)
    t0 = torch.zeros([1, B], device=dev, dtype=torch.int64)
    sm._write_chunk_to_cache(chunk_latents=chunks[0], conditional_dict=cond, timestep=t0, kv_cache=kv, crossattn_cache=ca, chunk_start_frame=0)
    sm._finalize_relative_sink_capture(kv)
    for j in range(1, c):
        gen(noisy_image_or_video=chunks[j], conditional_dict=cond, timestep=t0, kv_cache=kv, crossattn_cache=ca, current_start=j * B * FSL)
    out = []
    for s in range(seeds):
        g = torch.Generator(device=dev).manual_seed(1000 * c + s)
        noisy = torch.randn([1, B, *chunks[0].shape[2:]], device=dev, dtype=torch.bfloat16, generator=g)
        for si, t in enumerate(steps):
            ts = torch.ones([1, B], device=dev, dtype=torch.int64) * t
            _, x0 = gen(noisy_image_or_video=noisy, conditional_dict=cond, timestep=ts, kv_cache=kv, crossattn_cache=ca, current_start=c * B * FSL)
            if si < len(steps) - 1:
                eps = torch.randn(x0.flatten(0, 1).shape, device=dev, dtype=torch.bfloat16, generator=g)
                noisy = sm.scheduler.add_noise(x0.flatten(0, 1), eps, steps[si + 1] * torch.ones([B], device=dev, dtype=torch.long)).unflatten(0, x0.shape[:2])
        out.append(x0[0].float())
    return torch.stack(out)
def es(X, y):
    n = lambda z: z.pow(2).mean().sqrt().item()
    S = X.shape[0]; t1 = np.mean([n(X[s] - y) for s in range(S)])
    t2 = np.mean([n(X[i] - X[j]) for i in range(S) for j in range(S) if i != j])
    return t1 - 0.5 * t2, t1, t2
os.makedirs(a.out, exist_ok=True); rows = []
for vi, f in enumerate(files):
    t_ = time.time()
    d = torch.load(os.path.join(a.data, f), map_location='cpu'); o = torch.load(os.path.join(a.data, files[(vi + 1) % len(files)]), map_location='cpu')
    gt = d['latent'][None].to(dev, torch.bfloat16); ot = o['latent'][None].to(dev, torch.bfloat16)
    cond = {'prompt_embeds': d['prompt_embeds'][None].to(dev, torch.bfloat16)}
    G = [gt[:, j * B:(j + 1) * B] for j in range(gt.shape[1] // B)]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for c in range(a.c0, a.c1 + 1):
            y = G[c][0].float()
            XG = predict(G[:c], cond, c, a.seeds)
            Xc = G[:c - 3] + [ot[:, (c - 3) * B:(c - 2) * B], ot[:, (c - 2) * B:(c - 1) * B], G[c - 1]]
            XX = predict(Xc, cond, c, a.seeds)
            XR = G[:c - 1] + [ot[:, (c - 1) * B:c * B]]          # positive control: swap the most recent chunk only
            XRr = predict(XR, cond, c, a.seeds)
            eg, eg1, eg2 = es(XG, y); ex, ex1, ex2 = es(XX, y); er, er1, er2 = es(XRr, y)
            rows.append(dict(video=f, chunk=c, esG=eg, errG=eg1, sprG=eg2, esX=ex, errX=ex1, sprX=ex2, esR=er, errR=er1, sprR=er2))
    json.dump(rows, open(os.path.join(a.out, 'harm_rows.json'), 'w'))
    r = [x for x in rows if x['video'] == f]
    print(f'[{vi}] {f} {time.time()-t_:.0f}s esG {np.mean([x["esG"] for x in r]):.4f} U {np.mean([x["esX"]-x["esG"] for x in r]):.4f}', flush=True)
print('HARM_DONE')
