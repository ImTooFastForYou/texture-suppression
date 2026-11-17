from ..texture_suppression.attention_processor import *

NUM_STEPS = 100


def replace_ip_adapter_processors(unet):

    new_processors = {}

    for name, old_processor in unet.attn_processors.items():

        if isinstance(old_processor, IPAdapterAttnProcessor2_0):

            new_processor = NegativeIPAdapterAttnProcessor2_0(
                hidden_size=old_processor.hidden_size,
                cross_attention_dim=old_processor.cross_attention_dim,
                num_tokens=old_processor.num_tokens,
                scale=old_processor.scale,
                lambda_layer=1.0,
                diffusion_coef=1.0,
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
            processor.diffusion_coef = coef


def callback_on_step_end(pipe, step, timestep, callback_kwargs):

    next_step = step + 1

    if next_step < NUM_STEPS:

        coef = diffusion_schedule(next_step, NUM_STEPS)

        update_diffusion_coef(pipe.unet, coef)

    return callback_kwargs
