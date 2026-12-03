import math
from .attention_processor import NegativeIPAdapterAttnProcessor2_0
from diffusers.models.attention_processor import IPAdapterAttnProcessor2_0


def resolve_layer_scale(layer_name, layer_scale):
    if isinstance(layer_scale, (int, float)):
        return float(layer_scale)
    for prefix in sorted(layer_scale.keys(), key=len, reverse=True):
        if layer_name.startswith(prefix):
            return float(layer_scale[prefix])
    return 0.0


def diffusion_schedule(step, total_steps, mode="window", t_start=0.05, t_end=0.65):
    progress = step / max(total_steps - 1, 1)
    if mode == "quad":
        return progress**2
    if mode == "bell":
        return math.sin(math.pi * progress)
    if mode == "window":
        if t_start <= progress <= t_end:
            u = (progress - t_start) / max(t_end - t_start, 1e-6)
            return math.sin(math.pi * u)
        return 0.0
    return 1.0


def update_diffusion_coef(unet, coef):
    for processor in unet.attn_processors.values():
        if isinstance(processor, NegativeIPAdapterAttnProcessor2_0):
            processor.diffusion_scale = coef


def update_layer_scales(unet, layer_scale, global_scale=1.0):
    for name, processor in unet.attn_processors.items():
        if isinstance(processor, NegativeIPAdapterAttnProcessor2_0):
            processor.layer_scale = (
                resolve_layer_scale(name, layer_scale) * global_scale
            )


def update_suppression_mode(unet, mode: str):
    for processor in unet.attn_processors.values():
        if isinstance(processor, NegativeIPAdapterAttnProcessor2_0):
            processor.mode = mode


def replace_ip_adapter_processors(unet, layer_scale=1.0, mode="ortho", cond_only=True):
    new_processors = {}
    for name, old_processor in unet.attn_processors.items():
        if isinstance(old_processor, IPAdapterAttnProcessor2_0):
            l_scale = resolve_layer_scale(name, layer_scale)
            new_processor = NegativeIPAdapterAttnProcessor2_0(
                hidden_size=old_processor.hidden_size,
                cross_attention_dim=old_processor.cross_attention_dim,
                num_tokens=old_processor.num_tokens,
                scale=old_processor.scale,
                layer_scale=l_scale,
                diffusion_scale=1.0,
                mode=mode,
                cond_only=cond_only,
            )
            new_processor.load_state_dict(old_processor.state_dict())
            reference = old_processor.to_k_ip[0].weight
            new_processor.to(device=reference.device, dtype=reference.dtype)
            new_processors[name] = new_processor
        else:
            new_processors[name] = old_processor
    unet.set_attn_processor(new_processors)
