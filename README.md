# Privileged On-Policy Self-Distillation Regresses to a Prior-Averaged Target

Code and per-clip results for the paper of the same title.

When on-policy self-distillation gives the teacher privileged context (for example the ground-truth
history of a real video) that is drawn independently of the student's own rollout, the squared-error
fixed point is the teacher field averaged over the *prior* of the context, not over its posterior given
the student's state. The optimal student then ignores its own history, and mixtures collapse towards
their mean. This repository contains the exact two-dimensional example and the measurements on a
Self-Forcing Wan2.1-T2V-1.3B generator trained with the OPSD-V recipe.

## Layout

| Path | Content |
|---|---|
| `toy/toy_fixedpoint.py` | Exact fixed points of privileged self-distillation on Gaussian mixtures (prior-averaged target, SNIS with exact or Tweedie weights) |
| `src/measure.py` | Prior-averaging bias (null-corrected split-half estimate) and history sensitivity H |
| `src/train_arm.py` | LoRA training variants: `prior` (recipe), `post` (SNIS over shifted real histories), `unif` (uniform weights), `paired` (student history = noised real history) |
| `src/gen_eval.py`, `src/feats.py` | Long rollouts, DINOv2/CLIP features, seed diversity |
| `src/harm.py` | Teacher-forced next-chunk prediction, latent energy score, use of older history U |
| `src/fetch_long.py`, `src/prep2.py` | OpenVid-1M long-clip selection and latent/text-embedding preparation |
| `scripts/` | SLURM job scripts (set `PRIVSD_ROOT` to the working directory) |
| `data/` | Clip manifests (OpenVid-1M paths and captions) and the train/measure/gen splits |
| `results/` | Per-clip measurement rows, generation features, harm-test rows, training logs |
| `paper/` | Scripts that produce every number and figure in the paper from `results/` |

## Reproducing the paper's numbers and figures

```bash
pip install numpy scipy matplotlib
python paper/make_table.py      # writes results/numbers.json
python paper/make_fig_toy.py    # figs/fig_toy.pdf
python paper/make_fig_video.py  # figs/fig_video.pdf
```

## Running the GPU experiments

The video experiments run on top of the public OPSD-V code base and its Self-Forcing checkpoint.
Clone that code base into `OPSD-V/` (or set `OPSDV=/path/to/OPSD-V`), download OpenVid-1M parts with
`src/fetch_long.py`, prepare latents with `src/prep2.py`, then use `scripts/job2.sh` (training and
evaluation), `scripts/job3.sh` (paired variants with matched step size) and `scripts/job4.sh` (harm
test). The ARM build of PyTorch has no `flash_attn`; `src/pcommon.py` patches the attention calls to
PyTorch SDPA with key-length masks.

## License

MIT
