import torch
from texture_suppression.attention_modification import (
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
    schedule="window",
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
        update_diffusion_coef(
            pipeline.components["unet"],
            diffusion_schedule(0, num_steps, schedule),
        )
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
    def __init__(
        self,
        name,
        category_name,
        seed,
        category_config,
        schedule="window",
        num_steps=30,
    ):
        self.name = name
        self.category_name = category_name
        self.seed = seed
        self.category_config = category_config
        self.schedule = schedule
        self.num_steps = num_steps

    def run_experiment(self, pipeline, callback_on_step_end):
        unet = pipeline.components["unet"]
        update_diffusion_coef(unet, diffusion_schedule(0, self.num_steps))
        print(f"Starting experiment {self.name} on seed {self.seed}...")
        for prompt in self.category_config["prompts"]:
            print(f"\nRunning prompt: {prompt["text"]}")
            print("\nGenerating baseline...")
            output_baseline = (
                "outputs/baselines/"
                + self.category_name
                + "/"
                + prompt["id"]
                + "/"
                + str(self.seed)
                + "/baseline.jpg"
            )
            baseline_path = Path(output_baseline)
            if not baseline_path.exists():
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
                    + self.name
                    + "/"
                    + self.category_name
                    + "/"
                    + prompt["id"]
                    + "/suppressed/"
                    + str(self.seed)
                    + "/"
                    + image_path.split("/")[-1]
                )
                suppressed_path = Path(output_suppressed)
                if suppressed_path.exists():
                    continue
                suppressed_path.parent.mkdir(parents=True, exist_ok=True)
                generate_image(
                    pipeline,
                    prompt["text"],
                    image,
                    self.num_steps,
                    self.seed,
                    self.schedule,
                    False,
                    callback_on_step_end,
                ).save(output_suppressed)
        print("\nExperiment has been run entirely.\n")
