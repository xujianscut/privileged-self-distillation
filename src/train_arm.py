"""privsd step 2: short OPSD-V LoRA training, four teacher-target arms (pre-registered in plan.md).
  prior : OPSD-V as released (teacher cache = GT first chunk + GT history + teacher's latest chunk)
  post  : K teacher caches whose history is the GT video shifted by delta_k chunks; target = SNIS mix,
          weights w_k ~ exp(-||eps_hat_k||^2 / 2), eps_hat = x0_hat + v  (Tweedie likelihood of the student's state)
  unif  : same K caches, uniform weights (null control for the weighting)
  paired: teacher as prior; student's older history replaced by the same GT history plus noise (paired, off-policy history)
Teacher = base weights (LoRA disabled), i.e. EMA 0.9999 limit. Data parallel via torchrun (manual grad all-reduce).
"""
import os, sys, json, time, math, random, argparse
import numpy as np, torch, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument('--arm', required=True, choices=['prior', 'post', 'unif', 'paired'])
p.add_argument('--data', required=True); p.add_argument('--train_list', required=True)
p.add_argument('--out', required=True)
p.add_argument('--iters', type=int, default=150); p.add_argument('--bs', type=int, default=8)
p.add_argument('--lr', type=float, default=2e-5)
p.add_argument('--W', type=int, default=30); p.add_argument('--loss_start', type=int, default=6)
p.add_argument('--deltas', default='-2,-1,0,1,2')
p.add_argument('--paired_t', type=int, default=60)   # timestep of noise added to GT history for the paired arm
p.add_argument('--seed', type=int, default=0); p.add_argument('--save_every', type=int, default=50)
p.add_argument('--max_samples', type=int, default=0)  # smoke test: stop after this many samples
a = p.parse_args()
for _k in ['data', 'train_list', 'out']:
    if getattr(a, _k): setattr(a, _k, os.path.abspath(getattr(a, _k)))
import pcommon as P

ddp = 'RANK' in os.environ
if ddp:
    dist.init_process_group('nccl'); rank, ws_ = dist.get_rank(), dist.get_world_size()
else:
    rank, ws_ = 0, 1
dev = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))); torch.cuda.set_device(dev)
random.seed(a.seed); torch.manual_seed(a.seed)          # identical LoRA init on every rank
cfg, m, sm = P.build(dev, lora=True)
gen = m.generator
for n_, p_ in gen.named_parameters(): p_.requires_grad_('lora_' in n_)
params = [p_ for p_ in gen.parameters() if p_.requires_grad]
for p_ in params: p_.data = p_.data.float()   # fp32 master LoRA weights; autocast handles bf16 matmuls

def sync_diff():
    """max over parameters of |p - p_rank0| (0 when replicas agree)"""
    if not ddp: return 0.0
    mx = torch.zeros((), device=dev)
    for p_ in params:
        ref = p_.data.clone(); dist.broadcast(ref, 0); mx = torch.maximum(mx, (p_.data - ref).abs().max())
    dist.all_reduce(mx, op=dist.ReduceOp.MAX); return float(mx)
if ddp:
    for p_ in params: dist.broadcast(p_.data, 0)
d0 = sync_diff(); assert d0 == 0.0, d0
if rank == 0: print('LoRA replicas identical at init:', d0, 'n_params', sum(p_.numel() for p_ in params), flush=True)
random.seed(a.seed * 100 + rank + 1); torch.manual_seed(a.seed * 100 + rank + 1)   # per-rank rollout noise
opt = torch.optim.AdamW(params, lr=a.lr, betas=(cfg.beta1, cfg.beta2))
B = int(sm.num_frame_per_block); steps = list(sm.inference_pipeline.denoising_step_list); FSL = sm.frame_seq_length
deltas = [int(x) for x in a.deltas.split(',')] if a.arm in ('post', 'unif') else [0]
files = [l.strip() for l in open(a.train_list) if l.strip()]
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, f'log_rank{rank}.jsonl'), 'a')

def fwd(noisy, cond, ts, kv, ca, start):
    return gen(noisy_image_or_video=noisy, conditional_dict=cond, timestep=ts, kv_cache=kv, crossattn_cache=ca,
               current_start=start * FSL)

def new_cache(first, cond, wstart, teacher):
    kv = sm._build_empty_kv_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
    ca = sm._build_empty_crossattn_cache(batch_size=1, dtype=torch.bfloat16, device=dev)
    sm._set_empty_cache_global_start([kv], wstart * FSL)
    sm._prepare_relative_sink_mode(kv)
    t0 = torch.zeros([1, first.shape[1]], device=dev, dtype=torch.int64)
    sm._write_chunk_to_cache(chunk_latents=first, conditional_dict=cond, timestep=t0, kv_cache=kv, crossattn_cache=ca,
                             chunk_start_frame=wstart, use_teacher_ema=teacher)
    sm._finalize_relative_sink_capture(kv)
    return kv, ca

it_counter = [0]
def train_sample(gt60, cond):
    T = gt60.shape[1]
    wstart = random.choice(list(range(0, T - a.W + 1, B)))
    sm.reset_state()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if hasattr(sm.inference_pipeline, 'local_attn_size'):
            gen.model.local_attn_size = int(sm.inference_pipeline.local_attn_size)
            sm.inference_pipeline._set_all_modules_max_attention_size(int(sm.inference_pipeline.local_attn_size))
        first = gt60[:, wstart:wstart + B]
        skv, sca = new_cache(first, cond, wstart, teacher=False)
        tc = [new_cache(first, cond, wstart, teacher=True) for _ in deltas]
        spans = []; cur = B
        n_terms = sum(len(steps) for c in range(B, a.W, B) if c >= a.loss_start)
        stats = dict(loss=0., ess=[], wmax=[], s_rms=[])
        while cur < a.W:
            start = wstart + cur
            noisy = torch.randn([1, B, *gt60.shape[2:]], device=dev, dtype=torch.bfloat16)
            need = cur >= a.loss_start
            for si, t in enumerate(steps):
                ts = torch.ones([1, B], device=dev, dtype=torch.int64) * t
                vs, xs = [], []
                P.teacher_mode(sm, True)
                with torch.no_grad():
                    for (kv, ca) in tc:
                        v_, x_ = fwd(noisy, cond, ts, kv, ca, start); vs.append(v_.float()); xs.append(x_.float())
                P.teacher_mode(sm, False)
                V = torch.stack(vs)
                if a.arm == 'post':
                    # Tweedie likelihood of the student's state under candidate k, in fp32:
                    # eps_hat = x_t + (1 - sigma) v with sigma recovered from x0_hat = x_t - sigma v
                    xt = noisy.float(); sc = sm.scheduler
                    sig = float(sc.sigmas[(sc.timesteps.to(dev) - float(t)).abs().argmin()])   # exact sigma of this step
                    lw = []
                    for v_ in vs:
                        lw.append(-0.5 * ((xt + (1.0 - sig) * v_) ** 2).sum())
                    lw = torch.stack(lw)
                    w = torch.softmax(lw, 0)
                    if it_counter[0] < 4: print('SNIS step', si, 't', float(t), 'sigma', sig, 'ess', float(1.0 / (w ** 2).sum()), flush=True); it_counter[0] += 1
                else:
                    w = torch.full((len(vs),), 1.0 / len(vs), device=dev)
                target = (w.view(-1, *[1] * (V.dim() - 1)) * V).sum(0)
                ctx = torch.enable_grad() if need else torch.no_grad()
                with ctx:
                    sflow, sx0 = fwd(noisy, cond, ts, skv, sca, start)
                    if need:
                        loss = torch.mean((sflow.float() - target) ** 2)
                        (loss / n_terms / a.bs * ws_).backward()   # grads summed over ranks then /ws_ -> mean over global batch
                        stats['loss'] += float(loss.detach()) / n_terms
                        stats['ess'].append(float(1.0 / (w ** 2).sum())); stats.setdefault('ess_step', {}).setdefault(si, []).append(float(1.0 / (w ** 2).sum())); stats['wmax'].append(float(w.max()))
                        stats['s_rms'].append(float((target - sflow.detach().float()).pow(2).mean().sqrt()))
                sm._detach_cache_tensors([skv, sca] + [c for pair in tc for c in pair])
                if si < len(steps) - 1:
                    with torch.no_grad():
                        nt = steps[si + 1]
                        noisy = sm.scheduler.add_noise(sx0.detach().flatten(0, 1), torch.randn_like(sx0.detach().flatten(0, 1)),
                                                       nt * torch.ones([B], device=dev, dtype=torch.long)).unflatten(0, sx0.shape[:2])
            last_tx0 = [x_.to(torch.bfloat16) for x_ in xs]
            with torch.no_grad():
                t0 = torch.zeros([1, B], device=dev, dtype=torch.int64)
                fwd(sx0.detach().to(torch.bfloat16), cond, t0, skv, sca, start)            # student cache: own chunk
                for (kv, ca), tx in zip(tc, last_tx0):                                       # teacher caches: own latest chunk
                    sm._write_chunk_to_cache(chunk_latents=tx, conditional_dict=cond, timestep=t0, kv_cache=kv,
                                             crossattn_cache=ca, chunk_start_frame=start, use_teacher_ema=True)
                spans.append((start, B))
                if len(spans) >= 2:
                    rs0 = spans[-2][0]
                    for (kv, ca), d in zip(tc, deltas):
                        src = min(max(rs0 + d * B, 0), T - B)
                        sm._replace_cache_chunk_with_gt(kv_cache=kv, crossattn_cache=ca, gt_chunk_latents=gt60[:, src:src + B],
                                                        conditional_dict=cond, chunk_start_frame=rs0, use_teacher_ema=True)
                    if a.arm == 'paired':
                        g = gt60[:, rs0:rs0 + B]
                        gn = sm.scheduler.add_noise(g.flatten(0, 1), torch.randn_like(g.flatten(0, 1)),
                                                    a.paired_t * torch.ones([B], device=dev, dtype=torch.long)).unflatten(0, g.shape[:2])
                        sm._replace_cache_chunk_with_gt(kv_cache=skv, crossattn_cache=sca, gt_chunk_latents=gn,
                                                        conditional_dict=cond, chunk_start_frame=rs0, use_teacher_ema=False)
            cur += B
    del skv, sca, tc
    return stats

def save(it):
    if rank != 0: return
    import peft
    sd = peft.get_peft_model_state_dict(gen.model)
    torch.save(dict(generator_lora={k: v.detach().to(torch.bfloat16).cpu() for k, v in sd.items()}, step=it, arm=a.arm, args=vars(a)),
               os.path.join(a.out, f'lora_{it:04d}.pt'))

per_rank = a.bs // ws_
rng = random.Random(a.seed)        # same file order on every rank; each rank takes its slice
order = []
done_samples = 0
for it in range(1, a.iters + 1):
    t_it = time.time()
    while len(order) < a.bs: tmp = files[:]; rng.shuffle(tmp); order += tmp
    batch, order = order[:a.bs], order[a.bs:]
    mine = batch[rank * per_rank:(rank + 1) * per_rank]
    opt.zero_grad(set_to_none=True)
    recs = []
    for f in mine:
        d = torch.load(os.path.join(a.data, f), map_location='cpu')
        gt60 = d['latent'][None].to(dev, torch.bfloat16)
        cond = {'prompt_embeds': d['prompt_embeds'][None].to(dev, torch.bfloat16)}
        recs.append(train_sample(gt60, cond)); done_samples += 1
        if a.max_samples and done_samples >= a.max_samples: break
    if ddp:
        for p_ in params:
            if p_.grad is None: p_.grad = torch.zeros_like(p_)
            dist.all_reduce(p_.grad); p_.grad /= ws_
    gn = torch.nn.utils.clip_grad_norm_(params, float(cfg.get('max_grad_norm_generator', 10.0)))
    opt.step()
    sd_ = sync_diff() if (it == 1 or it % 50 == 0) else None
    r = dict(it=it, rank=rank, sync_diff=sd_, sec=time.time() - t_it, gnorm=float(gn), mem=torch.cuda.max_memory_allocated() / 2**30,
             loss=float(np.mean([s['loss'] for s in recs])),
             ess=float(np.mean([e for s in recs for e in s['ess']])), wmax=float(np.mean([e for s in recs for e in s['wmax']])),
             s_rms=float(np.mean([e for s in recs for e in s['s_rms']])),
             ess_step={k: float(np.mean([e for s in recs for e in s.get('ess_step', {}).get(k, [])])) for k in range(len(steps))})
    log.write(json.dumps(r) + '\n'); log.flush()
    if rank == 0: print(r, flush=True)
    if it % a.save_every == 0 or it == a.iters: save(it)
    if a.max_samples and done_samples >= a.max_samples: save(it); break
print('TRAIN_DONE', rank, flush=True)
