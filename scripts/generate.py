import torch
import yaml
from texture_suppression.attention_modification import (
    NUM_STEPS,
    replace_ip_adapter_processors,
    diffusion_schedule,
    update_diffusion_coef,
    callback_on_step_end,
)
from diffusers import StableDiffusionPipeline
from experiments import ExperimentCase

pipeline = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    dtype=torch.float16,
)

pipeline.load_ip_adapter(
    "h94/IP-Adapter",
    subfolder="models",
    weight_name="ip-adapter-plus_sd15.safetensors",
)

unet = pipeline.components["unet"]
replace_ip_adapter_processors(unet)
pipeline.enable_model_cpu_offload()
update_diffusion_coef(unet, diffusion_schedule(0, NUM_STEPS))

with open("configs/experiments.yaml", "r") as file:
    config = yaml.safe_load(file)

cracked_experiment = ExperimentCase("cracked", 0, config["categories"]["cracked"])

cracked_experiment.run_experiment(pipeline, callback_on_step_end)
