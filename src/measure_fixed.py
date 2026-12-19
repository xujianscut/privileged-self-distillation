"""Fixed-input history sensitivity and directional prior-averaging bias.

record (base model only): for each clip, the base model generates its own history (seed 0), K alternative
  histories from the same first chunk (seeds 1000+k), and the noisy states x_t of chunks c0..c1 along its own
  trajectory. Saved once and reused for every model, so all models are evaluated on identical inputs.
eval (any model): velocities at the recorded states with caches built from
  real  : ground-truth history
  own   : the recorded own history
  alt_k : every generated chunk replaced by alternative k
  old_k : chunks 1..c-2 from alternative k, most recent chunk c-1 own
  rec_k : only the most recent chunk c-1 from alternative k
usage: measure_fixed.py --mode record|eval --data DIR [--list L] --rec DIR [--out DIR --lora_path P]
"""
import os, sys, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument('--mode', required=True, choices=['record', 'eval'])
p.add_argument('--data', required=True); p.add_argument('--list', default=''); p.add_argument('--rec', required=True)
p.add_argument('--out', default=''); p.add_argument('--lora_path', default='')
p.add_argument('--K', type=int, default=8); p.add_argument('--c0', type=int, default=5); p.add_argument('--c1', type=int, default=9)
p.add_argument('--n', type=int, default=16)
a = p.parse_args()
a.data, a.rec = os.path.abspath(a.data), os.path.abspath(a.rec)
if a.out: a.out = os.path.abspath(a.out)
if a.list: a.list = os.path.abspath(a.list)
if a.lora_path: a.lora_path = os.path.abspath(a.lora_path)
files = ([l.strip() for l in open(a.list) if l.strip()] if a.list else
         sorted(f for f in os.listdir(a.data) if f.endswith('.pt')))[:a.n]
assert files, 'no clips'
probe = torch.load(os.path.join(a.data, files[0]), map_location='cpu')
need_te = 'prompt_embeds' not in probe
import pcommon as P
dev = torch.device('cuda'); torch.set_grad_enabled(False)
ls = torch.load(a.lora_path, map_location='cpu')['generator_lora'] if a.lora_path else None
if a.mode == 'record': assert ls is None, 'record with the base model only'
cfg, m, sm = P.build(dev, lora=bool(a.lora_path), lora_state=ls, text_encoder=need_te)
gen = m.generator.eval(); B = int(sm.num_frame_per_block); steps = list(sm.inference_pipeline.denoising_step_list)
FSL = sm.frame_seq_length

def condition(d):
    if 'prompt_embeds' in d: return {'prompt_embeds': d['prompt_embeds'][None].to(dev, torch.bfloat16)}
    return {k: v.detach().to(dev, torch.bfloat16) for k, v in m.text_encoder(text_prompts=[d['prompt']]).items()}

def cache(chunks, cond):
    """KV cache holding clean chunks at positions 0..len(chunks)-1 (same procedure as sampling)."""
    sm.reset_state()
    gen.model.local_attn_size = int(sm.inference_pipeline.local_attn_size)
    sm.inference_pipeline._set_all_modules_max_attention_size(int(sm.inference_pipeline.local_attn_size))
    kv = sm._build_empty_kv_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
    ca = sm._build_empty_crossattn_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
    sm._set_empty_cache_global_start([kv], 0); sm._prepare_relative_sink_mode(kv)
    t0 = torch.zeros([1, B], device=dev, dtype=torch.int64)
    sm._write_chunk_to_cache(chunk_latents=chunks[0], conditional_dict=cond, timestep=t0, kv_cache=kv, crossattn_cache=ca, chunk_start_frame=0)
    sm._finalize_relative_sink_capture(kv)
    for j in range(1, len(chunks)):
        gen(noisy_image_or_video=chunks[j], conditional_dict=cond, timestep=t0, kv_cache=kv, crossattn_cache=ca, current_start=j * B * FSL)
    return kv, ca

def call(kv, ca, cond, x, t, c):
    ts = torch.ones([1, B], device=dev, dtype=torch.int64) * t
    flow, x0 = gen(noisy_image_or_video=x, conditional_dict=cond, timestep=ts, kv_cache=kv, crossattn_cache=ca, current_start=c * B * FSL)
    return flow, x0

def generate(hist, cond, c, seed, record=None):
    """sample chunk c given clean history chunks 0..c-1; optionally record the noisy input at each step"""
    kv, ca = cache(hist, cond)
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn([1, B, *hist[0].shape[2:]], device=dev, dtype=torch.bfloat16, generator=g)
    for si, t in enumerate(steps):
        if record is not None: record[(c, si)] = x.detach().cpu()
        _, x0 = call(kv, ca, cond, x, t, c)
        if si < len(steps) - 1:
            eps = torch.randn(x0.flatten(0, 1).shape, device=dev, dtype=torch.bfloat16, generator=g)
            x = sm.scheduler.add_noise(x0.flatten(0, 1), eps, steps[si + 1] * torch.ones([B], device=dev, dtype=torch.long)).unflatten(0, x0.shape[:2])
    return x0.detach()

os.makedirs(a.rec, exist_ok=True)
if a.out: os.makedirs(a.out, exist_ok=True)
rows = []
for vi, f in enumerate(files):
    t_ = time.time()
    d = torch.load(os.path.join(a.data, f), map_location='cpu')
    gt = d['latent'][None].to(dev, torch.bfloat16); cond = condition(d)
    assert gt.shape[1] >= (a.c1 + 1) * B, (f, gt.shape)
    G = [gt[:, j * B:(j + 1) * B] for j in range(a.c1 + 1)]
    rp = os.path.join(a.rec, f.replace('.pt', '_rec.pt'))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if a.mode == 'record':
            states = {}; own = [G[0]]
            for j in range(1, a.c1 + 1):
                own.append(generate(own, cond, j, 1000003 * vi + j, states if j >= a.c0 else None))
            alts = []
            for k in range(a.K):
                h = [G[0]]
                for j in range(1, a.c1):
                    h.append(generate(h, cond, j, 1000 + 97 * k + 1000003 * vi + j))
                alts.append(torch.cat(h, 1).cpu())
            torch.save(dict(own=torch.cat(own, 1).cpu(), alts=torch.stack(alts), states=states), rp)
            print(f'[{vi}] {f} recorded {time.time()-t_:.0f}s', flush=True); continue
        R = torch.load(rp, map_location='cpu')
        own = [R['own'][:, j * B:(j + 1) * B].to(dev) for j in range(a.c1 + 1)]
        alts = [[R['alts'][k][:, j * B:(j + 1) * B].to(dev) for j in range(a.c1)] for k in range(a.K)]
        for c in range(a.c0, a.c1 + 1):
            hists = dict(real=[G[:c]], own=[own[:c]], realr=[G[:c - 1] + [own[c - 1]]],
                         alt=[[G[0]] + alts[k][1:c] for k in range(a.K)],
                         old=[[G[0]] + alts[k][1:c - 1] + [own[c - 1]] for k in range(a.K)],
                         rec=[own[:c - 1] + [alts[k][c - 1]] for k in range(a.K)])
            V = {key: [[None] * len(steps) for _ in hl] for key, hl in hists.items()}
            for key, hl in hists.items():
                for i, h in enumerate(hl):
                    kv, ca = cache(h, cond)
                    for si, t in enumerate(steps):
                        V[key][i][si] = call(kv, ca, cond, R['states'][(c, si)].to(dev), t, c)[0].float().flatten()
            for si in range(len(steps)):
                vo, vr = V['own'][0][si], V['real'][0][si]; n = vo.numel()
                A = torch.stack([V['alt'][i][si] for i in range(a.K)]); dk = A - vo
                Hf = float((dk ** 2).sum(1).mean() / n)
                Ho = float(torch.stack([((V['old'][i][si] - vo) ** 2).sum() for i in range(a.K)]).mean() / n)
                Hr = float(torch.stack([((V['rec'][i][si] - vo) ** 2).sum() for i in range(a.K)]).mean() / n)
                h2 = a.K // 2; dbar = dk.mean(0); s = vr - vo
                b2 = float(dk[:h2].mean(0) @ dk[h2:].mean(0) / n)
                sig2 = float(((A - A.mean(0)) ** 2).sum() / (a.K - 1) / n)
                s2 = float(s @ s / n)
                # recipe-matched version: older chunks swapped, most recent chunk kept (as in the OPSD-V teacher cache)
                Ao = torch.stack([V['old'][i][si] for i in range(a.K)]); do = Ao - vo; dob = do.mean(0)
                sr = V['realr'][0][si] - vo
                rec = dict(b2_old=float(do[:h2].mean(0) @ do[h2:].mean(0) / n), sig2_old=float(((Ao - Ao.mean(0)) ** 2).sum() / (a.K - 1) / n),
                           sr2=float(sr @ sr / n), cos_old=float(dob @ sr / (dob.norm() * sr.norm() + 1e-30)),
                           proj_old=float(dob @ sr / (sr @ sr + 1e-30)))
                rows.append(dict(video=f, chunk=c, step=si, H_full=Hf, H_old=Ho, H_rec=Hr, b2=b2, sig2=sig2, s2=s2, **rec,
                                 v2=float(vo @ vo / n), dbar2=float(dbar @ dbar / n),
                                 cos=float(dbar @ s / (dbar.norm() * s.norm() + 1e-30)),
                                 proj=float(dbar @ s / (s @ s + 1e-30))))
    if a.mode == 'eval':
        json.dump(rows, open(os.path.join(a.out, 'fixed_rows.json'), 'w'))
        r = [x for x in rows if x['video'] == f]
        print(f'[{vi}] {f} {time.time()-t_:.0f}s H_full {np.mean([x["H_full"] for x in r]):.5f} H_old {np.mean([x["H_old"] for x in r]):.5f} '
              f'H_rec {np.mean([x["H_rec"] for x in r]):.5f} cos {np.median([x["cos"] for x in r]):.3f} proj {np.median([x["proj"] for x in r]):.3f}', flush=True)
print('FIXED_DONE', a.mode)
