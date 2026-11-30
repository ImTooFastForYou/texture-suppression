import torch
from pathlib import Path
from glob import glob
from texture_suppression.attention_modification import (
    NUM_STEPS,
    replace_ip_adapter_processors,
    diffusion_schedule,
    update_diffusion_coef,
    callback_on_step_end,
)
from diffusers import StableDiffusionPipeline
from diffusers.utils import load_image

pipeline = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    dtype=torch.float16,
)

pipeline.load_ip_adapter(
    "h94/IP-Adapter",
    subfolder="models",
    weight_name="ip-adapter-plus_sd15.safetensors",
)

path = Path("dtd-r1.0.1/dtd/images/cracked")
image_paths = sorted(path.glob("cracked_0052.jpg"))
image = load_image(str(image_paths[0]))

unet = pipeline.components["unet"]
replace_ip_adapter_processors(unet)
pipeline.enable_model_cpu_offload()
update_diffusion_coef(unet, diffusion_schedule(0, NUM_STEPS))

### Generation without NegativeAttention ###

pipeline.set_ip_adapter_scale(0.0)
generator = torch.Generator(device="cpu").manual_seed(0)

result = pipeline(
    prompt="A close-up photograph of a cracked surface.",
    negative_prompt=(
        "deformed, ugly, wrong proportions, low resolution, "
        "bad anatomy, worst quality, low quality"
    ),
    ip_adapter_image=image,
    generator=generator,
    num_inference_steps=NUM_STEPS,
    height=512,
    width=512,
)

output_path = "outputs/baseline.png"
result.images[0].save(output_path)

print(f"Image saved to {output_path}")

# -----------------------------------------------------------------------------

### Generation with NegativeAttention ###
pipeline.set_ip_adapter_scale(1.0)
generator = torch.Generator(device="cpu").manual_seed(0)

result = pipeline(
    prompt="A close-up photograph of a cracked surface.",
    negative_prompt=(
        "deformed, ugly, wrong proportions, low resolution, "
        "bad anatomy, worst quality, low quality"
    ),
    ip_adapter_image=image,
    generator=generator,
    num_inference_steps=NUM_STEPS,
    height=512,
    width=512,
    callback_on_step_end=callback_on_step_end,
)

output_path = "outputs/baseline_negative.png"
result.images[0].save(output_path)

print(f"Image saved to {output_path}")
