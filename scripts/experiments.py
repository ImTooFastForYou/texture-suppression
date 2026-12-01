import torch
from texture_suppression.attention_modification import (
    replace_ip_adapter_processors,
    diffusion_schedule,
    update_diffusion_coef,
)
from diffusers.utils import load_image
from pathlib import Path


def generate_image(
    pipeline,
    prompt,
    texture_image,
    num_steps,
    seed,
    is_baseline=True,
    callback_on_step_end=None,
):
    pipeline.set_ip_adapter_scale(not is_baseline)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if is_baseline:
        result = pipeline(
            prompt=prompt,
            negative_prompt=(
                "deformed, ugly, wrong proportions, low resolution, "
                "bad anatomy, worst quality, low quality"
            ),
            ip_adapter_image=texture_image,
            generator=generator,
            num_inference_steps=num_steps,
        )
    else:
        result = pipeline(
            prompt=prompt,
            negative_prompt=(
                "deformed, ugly, wrong proportions, low resolution, "
                "bad anatomy, worst quality, low quality"
            ),
            ip_adapter_image=texture_image,
            generator=generator,
            num_inference_steps=num_steps,
            callback_on_step_end=callback_on_step_end,
        )

    return result.images[0]


class ExperimentCase:
    def __init__(self, category_name, seed, layer_scale, category_config, num_steps=30):
        self.category_name = category_name
        self.seed = seed
        self.category_config = category_config
        self.num_steps = num_steps
        self.layer_scale = layer_scale

    def run_experiment(self, pipeline, callback_on_step_end):
        unet = pipeline.components["unet"]
        replace_ip_adapter_processors(unet, self.layer_scale)
        pipeline.enable_model_cpu_offload()
        update_diffusion_coef(unet, diffusion_schedule(0, self.num_steps))
        for prompt in self.category_config["prompts"]:
            print(f"\nRunning prompt: {prompt["text"]}")
            print("\nGenerating baseline...")
            output_baseline = (
                "outputs/"
                + self.category_name
                + "/"
                + prompt["id"]
                + "/baseline/"
                + str(self.seed)
                + "/baseline.jpg"
            )
            baseline_path = Path(output_baseline)
            baseline_path.parent.mkdir(parents=True, exist_ok=True)
            image = load_image(self.category_config["references"][0])
            generate_image(
                pipeline, prompt["text"], image, self.num_steps, self.seed
            ).save(output_baseline)
            print("\nGenerating suppressed images...")
            for idx, image_path in enumerate(self.category_config["references"]):
                print(
                    f"\nImage n°{idx+1} out of {len(self.category_config["references"])}"
                )
                image = load_image(image_path)
                output_suppressed = (
                    "outputs/"
                    + self.category_name
                    + "/"
                    + prompt["id"]
                    + "/suppressed/"
                    + str(self.seed)
                    + "/"
                    + image_path.split("/")[-1]
                )
                suppressed_path = Path(output_suppressed)
                suppressed_path.parent.mkdir(parents=True, exist_ok=True)
                generate_image(
                    pipeline,
                    prompt["text"],
                    image,
                    self.num_steps,
                    self.seed,
                    False,
                    callback_on_step_end,
                ).save(output_suppressed)
        print("\nExperiment has been run entirely.")
