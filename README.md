# Prior Averaging in Privileged Self-Distillation Reduces History Sensitivity of Autoregressive Video Generators

Code and per-clip results for the paper of the same title.

When on-policy self-distillation gives the teacher privileged context (for example the ground-truth
history of a real video) that is drawn independently of the student's own rollout, the population
optimum of the squared-error objective is the teacher field averaged over the *prior* of the context.
The optimal student then ignores its older generated history, and mixtures collapse towards their mean.
This repository contains the two-dimensional example and the measurements on a Self-Forcing
Wan2.1-T2V-1.3B generator trained with the OPSD-V recipe.

## Layout

| Path | Content |
|---|---|
| `toy/toy_fixedpoint.py` | Population-optimal fields of privileged self-distillation on Gaussian mixtures (prior-averaged target, SNIS with Tweedie weights), mode coverage and MMD |
| `src/measure_fixed.py` | Fixed-input protocol: `record` stores the base model's states and own/alternative histories; `eval` gives history sensitivity (older / recent / all chunks swapped) and the prior-averaging bias (norm ratio, cosine, signed projection) for any LoRA |
| `src/train_arm.py` | LoRA training variants with identical initialisation on every replica: `prior` (recipe), `post` (SNIS over shifted real histories), `unif` (uniform weights), `paired` (student history = noised real history) |
| `src/dw.py` | Frobenius norm of the LoRA weight change |
| `src/gen_eval.py`, `src/feats.py` | Long rollouts, DINOv2/CLIP features, seed diversity |
| `src/harm.py` | Teacher-forced next-chunk prediction, latent energy score, use of older history and of the most recent chunk (positive control) |
| `src/measure.py` | Own-rollout measurement used for the released checkpoint (`results/rows_*.json`) |
| `src/fetch_long.py`, `src/prep2.py` | OpenVid-1M long-clip selection and latent/text-embedding preparation |
| `scripts/` | SLURM job scripts (set `PRIVSD_ROOT` to the working directory) |
| `data/` | Clip manifests (OpenVid-1M paths and captions) and the train/measure/gen splits |
| `results/rev/` | Fixed-input rows, generation features, harm-test rows, training logs and weight norms of all models in the paper |
| `results/step2/eval/{base,real}` | Generation features of the base model and of real clips |
| `paper/` | Scripts that produce every number and figure in the paper from `results/` |

## Reproducing the paper's numbers and figures

```bash
pip install numpy scipy matplotlib
python paper/make_table2.py     # writes results/rev/numbers.json
python paper/make_fig_toy.py    # figs/fig_toy.pdf
python paper/make_fig_video.py  # paper/figs/fig_video.pdf
```

## Running the GPU experiments

The video experiments run on top of the public OPSD-V code base and its Self-Forcing checkpoint.
Clone that code base into `OPSD-V/` (or set `OPSDV=/path/to/OPSD-V`), download OpenVid-1M parts with
`src/fetch_long.py`, prepare latents with `src/prep2.py`, then run `scripts/job5.sh` with `MODE=A`
(SNIS and uniform variants), `MODE=B` (recipe and 8x learning-rate variants, plus the fixed-input
recording and the base/released measurements) and `MODE=C` (8x learning-rate variants at iteration
150). `scripts/eval_one.sh` generates and featurises long rollouts. The ARM build of PyTorch has no
`flash_attn`; `src/pcommon.py` patches the attention calls to PyTorch SDPA with key-length masks.

## License

MIT
