"""Frobenius norm of the LoRA weight change, sqrt(sum_modules ||scale * B @ A||_F^2). usage: dw.py name=path ..."""
import sys, json, torch, yaml, os
scale = 1.0   # OPSD-V adapter: rank 256, alpha 256 -> alpha / rank = 1
out = {}
for spec in sys.argv[1:]:
    n, p = spec.split('=', 1)
    sd = torch.load(p, map_location='cpu')['generator_lora']
    tot = 0.0; nm = 0
    for k, A in sd.items():
        if 'lora_A' not in k: continue
        Bm = sd[k.replace('lora_A', 'lora_B')]
        tot += float((scale * Bm.double() @ A.double()).pow(2).sum()); nm += 1
    out[n] = dict(dW=tot ** 0.5, modules=nm); print(n, out[n], flush=True)
json.dump(out, open('dw.json', 'w'), indent=1)
