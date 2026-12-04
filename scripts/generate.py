import torch
import yaml
from pathlib import Path
from texture_suppression.attention_modification import (
    update_suppression_mode,
    update_layer_scales,
    replace_ip_adapter_processors,
)
from diffusers import StableDiffusionPipeline
from diffusers.utils import load_image
from experiments import ExperimentCase, generate_image, prepare_crops, make_callback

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
TEST_ON_CROP = True


if TEST_ON_CROP:
    SEED = config["generation"]["crop_seed"]
    CROP_DIR = Path("outputs/cropped_texture")
    crop_prompts = config["crop_prompts"]
    print("Generating baseline and crops...")
    meta = prepare_crops(pipeline, crop_prompts, CROP_DIR, NUM_STEPS, SEED)

    print("Starting suppressed images generation...")
    for mode in config["modes"]:
        if mode == "ortho":
            continue
        update_suppression_mode(unet, mode)
        mult = config["mode_multipliers"][mode]

        for schedule in config["schedules"]:
            callback = make_callback(schedule, NUM_STEPS)

            for profile_name, profile_dict in config["layer_profiles"].items():
                exp_name = f"{mode}_{schedule}_{profile_name}"
                update_layer_scales(unet, profile_dict, global_scale=mult)
                print(f"\nStarting generation for config: {exp_name}")

                for pid, item in meta.items():
                    print(f"\nGenerating suppressed image for prompt id: {pid}")
                    suppressed_path = CROP_DIR / "suppressed" / exp_name / f"{pid}.jpg"
                    if suppressed_path.exists():
                        continue
                    suppressed_path.parent.mkdir(parents=True, exist_ok=True)
                    crop_img = load_image(item["crop"])
                    generate_image(
                        pipeline,
                        item["text"],
                        crop_img,
                        NUM_STEPS,
                        SEED,
                        schedule,
                        False,
                        callback,
                    ).save(suppressed_path)
    print("\nGeneration for supression through cropped textures finished.")

else:
    category_list = list(config["categories"].keys())

    for mode in config["modes"]:
        update_suppression_mode(unet, mode)
        mult = config["mode_multipliers"][mode]

        for schedule in config["schedules"]:
            callback = make_callback(schedule, NUM_STEPS)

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
