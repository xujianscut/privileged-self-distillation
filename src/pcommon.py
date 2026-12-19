"""Shared setup for privsd step 2: SDPA patch (no flash_attn on ARM), model + optional LoRA, teacher = adapter-off base."""
import os, sys, importlib, torch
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
for _mn in ['wan.modules.model', 'wan.modules.causal_model', 'wan.modules.causal_model_infinity']:
    try:
        _mm = importlib.import_module(_mn)
        if hasattr(_mm, 'flash_attention'): _mm.flash_attention = _sdpa_flash
    except Exception as _e: print('skip', _mn, _e)
import torchvision.io as _tio
if not hasattr(_tio, 'write_video'): _tio.write_video = lambda *a, **k: None
from omegaconf import OmegaConf
from model import OPSDModel, OPSDStreamingTrainingModel

def build(dev, lora=False, lora_state=None, text_encoder=False):
    cfg = OmegaConf.merge(OmegaConf.load('configs/default_config.yaml'), OmegaConf.load('configs/train_self_forcing_lora.yaml'))
    cfg.use_text_encoder = bool(text_encoder)
    m = OPSDModel(cfg, dev)
    sd = torch.load(cfg.generator_ckpt, map_location='cpu')
    m.generator.load_state_dict(sd['generator'] if 'generator' in sd else sd['model'], strict=True)
    if lora:
        import peft
        from utils.lora_utils import configure_lora_for_model
        m.generator.model = configure_lora_for_model(m.generator.model, model_name='generator', lora_config=cfg.adapter, is_main_process=False)
        if lora_state is not None:
            peft.set_peft_model_state_dict(m.generator.model, lora_state)
    m.generator.to(dev, torch.bfloat16)
    m._initialize_inference_pipeline()
    sm = OPSDStreamingTrainingModel(m, cfg); sm.set_opsd_teacher_ema_shadow(None)
    if lora:
        lm = m.generator.model.base_model     # peft LoraModel
        def _swap():
            lm.disable_adapter_layers(); return ('off',)
        def _restore(b):
            if b is not None: lm.enable_adapter_layers()
        sm._swap_generator_to_ema = _swap
        sm._restore_generator_from_backup = _restore
    uncond = None
    return cfg, m, sm

def teacher_mode(sm, on):
    """True -> base weights (adapter off). No-op without LoRA."""
    mdl = sm.generator.model
    if hasattr(mdl, 'base_model') and hasattr(mdl.base_model, 'disable_adapter_layers'):
        (mdl.base_model.disable_adapter_layers if on else mdl.base_model.enable_adapter_layers)()
