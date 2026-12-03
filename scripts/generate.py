import torch
import yaml
from texture_suppression.attention_modification import (
    diffusion_schedule,
    update_diffusion_coef,
    update_suppression_mode,
    update_layer_scales,
    replace_ip_adapter_processors,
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

with open("configs/experiments.yaml", "r") as file:
    config = yaml.safe_load(file)

NUM_STEPS = config["generation"]["num_steps"]


def make_callback(schedule):
    def callback_on_step_end(pipe, step, timestep, callback_kwargs):
        next_step = step + 1
        if next_step < NUM_STEPS:
            coef = diffusion_schedule(next_step, NUM_STEPS, schedule)
            update_diffusion_coef(pipe.components["unet"], coef)
        return callback_kwargs

    return callback_on_step_end


category_list = list(config["categories"].keys())

for mode in config["modes"]:
    update_suppression_mode(unet, mode)
    mult = config["mode_multipliers"][mode]

    for schedule in config["schedules"]:
        callback = make_callback(schedule)

        for profile_name, profile_dict in config["layer_profiles"].items():
            exp_name = f"{mode}_{schedule}_{profile_name}"
            update_layer_scales(unet, profile_dict, global_scale=mult)

            for seed in config["seeds"]:
                for category in category_list:
                    experiment = ExperimentCase(
                        exp_name,
                        category,
                        seed,
                        config["categories"][category],
                        schedule,
                        NUM_STEPS,
                    )
                    experiment.run_experiment(pipeline, callback)
