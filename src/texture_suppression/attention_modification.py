from .attention_processor import *


def replace_ip_adapter_processors(unet, layer_scale):

    new_processors = {}

    for name, old_processor in unet.attn_processors.items():

        if isinstance(old_processor, IPAdapterAttnProcessor2_0):

            new_processor = NegativeIPAdapterAttnProcessor2_0(
                hidden_size=old_processor.hidden_size,
                cross_attention_dim=old_processor.cross_attention_dim,
                num_tokens=old_processor.num_tokens,
                scale=old_processor.scale,
                layer_scale=layer_scale,
                diffusion_scale=1.0,
            )

            new_processor.load_state_dict(old_processor.state_dict())

            reference = old_processor.to_k_ip[0].weight
            new_processor.to(
                device=reference.device,
                dtype=reference.dtype,
            )

            new_processors[name] = new_processor

        else:
            new_processors[name] = old_processor

    unet.set_attn_processor(new_processors)


def diffusion_schedule(step, total_steps):
    progress = step / max(total_steps - 1, 1)

    return progress**2


def update_diffusion_coef(unet, coef):

    for processor in unet.attn_processors.values():

        if isinstance(processor, NegativeIPAdapterAttnProcessor2_0):
            processor.diffusion_scale = coef
