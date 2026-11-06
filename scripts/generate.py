import torch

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

pipeline.set_ip_adapter_scale(0.5)

pipeline.enable_model_cpu_offload()

image = load_image(
    "https://huggingface.co/datasets/huggingface/"
    "documentation-images/resolve/main/"
    "diffusers/ip_adapter_diner.png"
)

generator = torch.Generator(device="cpu").manual_seed(0)

result = pipeline(
    prompt="A polar bear sitting in a chair drinking a milkshake",
    negative_prompt=(
        "deformed, ugly, wrong proportions, low resolution, "
        "bad anatomy, worst quality, low quality"
    ),
    ip_adapter_image=image,
    generator=generator,
    num_inference_steps=100,
    height=512,
    width=512,
)

output_path = "outputs/baseline.png"
result.images[0].save(output_path)

print(f"Image saved to {output_path}")
