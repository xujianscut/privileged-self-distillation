"""privsd step 2 eval, part 1: student-only long rollouts (deployment path) from the GT first chunk.
Saves latents [S, T, 16, 60, 104] per held-out video."""
import os, sys, json, time, random, argparse
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument('--data', required=True); p.add_argument('--list', required=True); p.add_argument('--out', required=True)
p.add_argument('--lora_path', default=''); p.add_argument('--seeds', type=int, default=3); p.add_argument('--T', type=int, default=60)
a = p.parse_args()
for _k in ['data', 'list', 'out', 'lora_path']:
    if getattr(a, _k): setattr(a, _k, os.path.abspath(getattr(a, _k)))
import pcommon as P
dev = torch.device('cuda'); torch.set_grad_enabled(False)
ls = torch.load(a.lora_path, map_location='cpu')['generator_lora'] if a.lora_path else None
cfg, m, sm = P.build(dev, lora=bool(a.lora_path), lora_state=ls)
gen = m.generator.eval(); B = int(sm.num_frame_per_block); steps = list(sm.inference_pipeline.denoising_step_list); FSL = sm.frame_seq_length

def rollout(gt, cond, seed):
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    sm.reset_state()
    gen.model.local_attn_size = int(sm.inference_pipeline.local_attn_size)
    sm.inference_pipeline._set_all_modules_max_attention_size(int(sm.inference_pipeline.local_attn_size))
    kv = sm._build_empty_kv_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
    ca = sm._build_empty_crossattn_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
    sm._set_empty_cache_global_start([kv], 0); sm._prepare_relative_sink_mode(kv)
    first = gt[:, :B]; t0 = torch.zeros([1, B], device=dev, dtype=torch.int64)
    sm._write_chunk_to_cache(chunk_latents=first, conditional_dict=cond, timestep=t0, kv_cache=kv, crossattn_cache=ca, chunk_start_frame=0)
    sm._finalize_relative_sink_capture(kv)
    out = [first]; cur = B
    while cur < a.T:
        noisy = torch.randn([1, B, *gt.shape[2:]], device=dev, dtype=torch.bfloat16)
        for si, t in enumerate(steps):
            ts = torch.ones([1, B], device=dev, dtype=torch.int64) * t
            _, x0 = gen(noisy_image_or_video=noisy, conditional_dict=cond, timestep=ts, kv_cache=kv, crossattn_cache=ca, current_start=cur * FSL)
            if si < len(steps) - 1:
                noisy = sm.scheduler.add_noise(x0.flatten(0, 1), torch.randn_like(x0.flatten(0, 1)),
                                               steps[si + 1] * torch.ones([B], device=dev, dtype=torch.long)).unflatten(0, x0.shape[:2])
        gen(noisy_image_or_video=x0, conditional_dict=cond, timestep=t0, kv_cache=kv, crossattn_cache=ca, current_start=cur * FSL)
        out.append(x0); cur += B
    return torch.cat(out, 1)[0]

files = [l.strip() for l in open(a.list) if l.strip()]
os.makedirs(a.out, exist_ok=True)
for f in files:
    dst = os.path.join(a.out, f)
    if os.path.exists(dst): continue
    t_ = time.time()
    d = torch.load(os.path.join(a.data, f), map_location='cpu')
    gt = d['latent'][None, :a.T].to(dev, torch.bfloat16)
    cond = {'prompt_embeds': d['prompt_embeds'][None].to(dev, torch.bfloat16)}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        z = torch.stack([rollout(gt, cond, s) for s in range(a.seeds)]).cpu()
    torch.save(dict(latents=z, prompt=d['prompt']), dst)
    print(f, z.shape, f'{time.time()-t_:.0f}s', flush=True)
print('GEN_DONE')
