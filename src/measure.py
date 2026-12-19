"""Step 1: prior-averaging bias in OPSD-V (pre-registered in plan.md).
Teacher = student weights (no EMA shadow -> OPSD-V step-0 state). Student rollout fixed per seed;
teacher cache history swapped among: real GT, own (student's own chunks), alt_k (model samples from same first chunk).
"""
import os, sys, json, argparse, random, time
import numpy as np, torch
from omegaconf import OmegaConf
REPO = os.environ.get('OPSDV', os.path.abspath('OPSD-V')); sys.path.insert(0, REPO); os.chdir(REPO)
import torch.nn.functional as _F
def _sdpa_flash(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None, q_scale=None,
                causal=False, window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16, version=None):
    od = q.dtype; Lk = k.shape[1]
    qq, kk, vv = (x.transpose(1, 2).to(dtype) for x in (q, k, v))
    if q_scale is not None: qq = qq * q_scale
    mask = None
    if k_lens is not None:
        mask = (torch.arange(Lk, device=q.device)[None, :] < k_lens.to(q.device)[:, None])[:, None, None, :]
    o = _F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, is_causal=causal, scale=softmax_scale)
    return o.transpose(1, 2).contiguous().to(od)
import wan.modules.attention as _wa
_wa.flash_attention = _sdpa_flash
import importlib
for _mn in ['wan.modules.model', 'wan.modules.causal_model', 'wan.modules.causal_model_infinity']:
    try:
        _mm = importlib.import_module(_mn)
        if hasattr(_mm, 'flash_attention'): _mm.flash_attention = _sdpa_flash; print('patched', _mn)
    except Exception as _e: print('skip', _mn, _e)
import torchvision.io as _tio
if not hasattr(_tio, 'write_video'): _tio.write_video = lambda *a, **k: None
from model import OPSDModel, OPSDStreamingTrainingModel

p = argparse.ArgumentParser()
p.add_argument('--latents', required=True)      # dir with {i}.pt: dict(latent=[T,16,60,104], prompt=str)
p.add_argument('--out', required=True)
p.add_argument('--K', type=int, default=8)
p.add_argument('--W', type=int, default=30)     # latent frames in window (10 chunks)
p.add_argument('--c0', type=int, default=5)     # first measured chunk index
p.add_argument('--lora', action='store_true')
p.add_argument('--lora_path', default='')
p.add_argument('--list', default='')
p.add_argument('--n', type=int, default=16)
a = p.parse_args()

cfg = OmegaConf.merge(OmegaConf.load('configs/default_config.yaml'), OmegaConf.load('configs/train_self_forcing_lora.yaml'))
cfg.use_text_encoder = True
dev = torch.device('cuda'); torch.set_grad_enabled(False)
m = OPSDModel(cfg, dev)
sd = torch.load(cfg.generator_ckpt, map_location='cpu')
m.generator.load_state_dict(sd['generator'] if 'generator' in sd else sd['model'], strict=True)
if a.lora:
    import peft
    from utils.lora_utils import configure_lora_for_model
    m.generator.model = configure_lora_for_model(m.generator.model, model_name='generator', lora_config=cfg.adapter, is_main_process=True)
    lc = torch.load(a.lora_path or 'checkpoints/opsdv_self_forcing_lora.pt', map_location='cpu')
    peft.set_peft_model_state_dict(m.generator.model, lc['generator_lora'])
    print('loaded OPSD-V student LoRA, step', lc.get('step'))
m.generator.to(dev, torch.bfloat16).eval(); m.vae.to(dev)
m._initialize_inference_pipeline()
sm = OPSDStreamingTrainingModel(m, cfg); sm.set_opsd_teacher_ema_shadow(None)
B = int(sm.num_frame_per_block); steps = sm.inference_pipeline.denoising_step_list
m.text_encoder.to(dev, torch.bfloat16)
uncond = {k: v.to(torch.bfloat16) for k, v in m.text_encoder(text_prompts=[cfg.negative_prompt]).items()}

def rollout(cond, gt, seed, teacher=True, rec_from=None):
    """replica of compute_opsd_generator_loss without loss; returns student chunks + recorded flows"""
    torch.manual_seed(seed); torch.cuda.manual_seed(seed); random.seed(seed)
    sm.setup_opsd_sequence(cond, uncond, gt, window_start_override=0)
    sm.state['opsd_window_frames'] = a.W
    cur = int(sm.state['current_length']); chunks = [gt[:, :B].clone()]; rec = {}
    while cur < a.W:
        nf = min(B, a.W - cur); start = cur; ci = cur // B
        noisy = torch.randn([1, nf, *gt.shape[2:]], device=dev, dtype=torch.bfloat16)
        if hasattr(sm.inference_pipeline, 'local_attn_size'):
            sm.generator.model.local_attn_size = int(sm.inference_pipeline.local_attn_size)
            sm.inference_pipeline._set_all_modules_max_attention_size(int(sm.inference_pipeline.local_attn_size))
        sm._clear_future_context(sm.teacher_kv_cache1)
        tchunk = None
        for k, t in enumerate(steps):
            ts = torch.ones([1, nf], device=dev, dtype=torch.int64) * t
            rs = torch.random.get_rng_state(); crs = torch.cuda.get_rng_state(dev)
            if teacher:
                tflow, tchunk = sm.generator(noisy_image_or_video=noisy, conditional_dict=cond, timestep=ts,
                                             kv_cache=sm.teacher_kv_cache1, crossattn_cache=sm.teacher_crossattn_cache,
                                             current_start=start * sm.frame_seq_length)
            torch.random.set_rng_state(rs); torch.cuda.set_rng_state(crs, dev)
            sflow, schunk = sm.generator(noisy_image_or_video=noisy, conditional_dict=cond, timestep=ts,
                                         kv_cache=sm.student_kv_cache1, crossattn_cache=sm.student_crossattn_cache,
                                         current_start=start * sm.frame_seq_length)
            if teacher and rec_from is not None and ci >= rec_from:
                rec[(ci, k)] = (sflow.float().clone(), tflow.float().clone())
            if k < len(steps) - 1:
                nt = steps[k + 1]
                tn = torch.randn_like(schunk.flatten(0, 1))
                noisy = sm.scheduler.add_noise(schunk.flatten(0, 1), tn, nt * torch.ones([nf], device=dev, dtype=torch.long)).unflatten(0, schunk.shape[:2])
        ctx_t = torch.ones([1, nf], device=dev, dtype=torch.int64) * sm.inference_pipeline.context_noise
        cn = sm.scheduler.add_noise(schunk.flatten(0, 1), torch.randn_like(schunk.flatten(0, 1)), ctx_t.flatten(0, 1)).unflatten(0, schunk.shape[:2])
        sm.generator(noisy_image_or_video=cn, conditional_dict=cond, timestep=ctx_t, kv_cache=sm.student_kv_cache1,
                     crossattn_cache=sm.student_crossattn_cache, current_start=start * sm.frame_seq_length)
        if teacher:
            tsrc = tchunk
        else:
            tsrc = schunk
        tcn = sm.scheduler.add_noise(tsrc.flatten(0, 1), torch.randn_like(tsrc.flatten(0, 1)), ctx_t.flatten(0, 1)).unflatten(0, tsrc.shape[:2])
        if teacher:
            sm._write_chunk_to_cache(chunk_latents=tcn, conditional_dict=cond, timestep=ctx_t, kv_cache=sm.teacher_kv_cache1,
                                     crossattn_cache=sm.teacher_crossattn_cache, chunk_start_frame=start, use_teacher_ema=True)
        spans = sm.state['opsd_generated_chunk_spans']; spans.append((start, nf))
        if teacher and len(spans) >= 2:
            rs0, rn = spans[-2]
            sm._replace_cache_chunk_with_gt(kv_cache=sm.teacher_kv_cache1, crossattn_cache=sm.teacher_crossattn_cache,
                                            gt_chunk_latents=gt[:, rs0:rs0 + rn], conditional_dict=cond,
                                            chunk_start_frame=rs0, use_teacher_ema=True)
        chunks.append(schunk.detach().clone()); cur += nf
    return torch.cat(chunks, 1), rec

files = ([l.strip() for l in open(a.list) if l.strip()] if a.list else sorted(f for f in os.listdir(a.latents) if f.endswith('.pt')))[:a.n]
os.makedirs(a.out, exist_ok=True); rows = []
for vi, f in enumerate(files):
    t0 = time.time()
    d = torch.load(os.path.join(a.latents, f)); gt = d['latent'][None, :a.W].to(dev, torch.bfloat16)
    cond = {k: v.detach().to(torch.bfloat16) for k, v in m.text_encoder(text_prompts=[d['prompt']]).items()}
    # alt histories: model samples from same first chunk (teacher skipped; only student chunks used)
    alts = [rollout(cond, gt, 1000 + k, teacher=False)[0] for k in range(a.K)]
    # seed-0 measurement: real first (also yields own history), then own, then alts
    own, rec_real = rollout(cond, gt, 0, teacher=True, rec_from=a.c0)
    _, rec_own = rollout(cond, own, 0, teacher=True, rec_from=a.c0)
    rec_alt = [rollout(cond, h, 0, teacher=True, rec_from=a.c0)[1] for h in alts]
    for key in sorted(rec_real):
        vs, vr = rec_real[key]; vs2, vo = rec_own[key]
        va = torch.stack([r[key][1] for r in rec_alt]); vsa = torch.stack([r[key][0] for r in rec_alt])
        n = vs.numel()
        dk = (va - vo).flatten(1)
        h = a.K // 2; mA, mB = dk[:h].mean(0), dk[h:].mean(0)
        row = dict(video=f, chunk=key[0], step=key[1],
                   s_rms=float((vr - vs).norm() / n ** .5),
                   v_rms=float(vs.norm() / n ** .5),
                   own_vs_student=float((vo - vs).norm() / n ** .5),
                   student_drift=float(max((vs2 - vs).abs().max(), (vsa - vs).abs().max())),
                   b2=float(mA @ mB / n),
                   H=float((dk ** 2).sum(1).mean() / n),
                   sig2=float(((va - va.mean(0)).flatten(1) ** 2).sum(1).sum() / (a.K - 1) / n),
                   real_minus_altmean_rms=float((vr - va.mean(0)).norm() / n ** .5))
        row['ratio'] = (max(row['b2'], 0) ** .5) / row['s_rms']
        row['ratio_corr'] = (max(row['b2'] - row['sig2'], 0) ** .5) / row['s_rms']
        rows.append(row)
    torch.save(dict(own=own.cpu(), alts=[x.cpu() for x in alts]), os.path.join(a.out, f'hist_{vi}.pt'))
    json.dump(rows, open(os.path.join(a.out, 'rows.json'), 'w'))
    rr = [r['ratio'] for r in rows if r['video'] == f]
    rc = [r['ratio_corr'] for r in rows if r['video'] == f]
    print(f'[{vi}] {f} {time.time()-t0:.0f}s median ratio {np.median(rr):.3f} corr {np.median(rc):.3f}  sanity own/s {np.median([r["own_vs_student"]/r["s_rms"] for r in rows if r["video"]==f]):.3f} drift {max(r["student_drift"] for r in rows if r["video"]==f):.2e}', flush=True)
