import torch
from texture_suppression.attention_modification import (
    diffusion_schedule,
    update_diffusion_coef,
)
from diffusers.utils import load_image
from pathlib import Path
import json
import matplotlib

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
from PIL import Image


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


def make_callback(schedule, num_steps):
    def callback_on_step_end(pipe, step, timestep, callback_kwargs):
        next_step = step + 1
        if next_step < num_steps:
            coef = diffusion_schedule(next_step, num_steps, schedule)
            update_diffusion_coef(pipe.components["unet"], coef)
        return callback_kwargs

    return callback_on_step_end


def crop_texture(img, save_path):
    box = {}
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img)
    ax.set_title("Draw a rectangle on the texture and close the window")

    def onselect(eclick, erelease):
        x1, y1 = int(min(eclick.xdata, erelease.xdata)), int(
            min(eclick.ydata, erelease.ydata)
        )
        x2, y2 = int(max(eclick.xdata, erelease.xdata)), int(
            max(eclick.ydata, erelease.ydata)
        )
        if x2 > x1 and y2 > y1:
            box["coords"] = [x1, y1, x2, y2]

    _ = RectangleSelector(ax, onselect, useblit=True, interactive=True)
    plt.show()
    plt.close(fig)

    if "coords" not in box:
        return None

    x1, y1, x2, y2 = box["coords"]
    crop = img.crop((x1, y1, x2, y2))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(save_path)
    return box["coords"]


def prepare_crops(pipeline, crop_prompts, crop_dir, num_steps, seed):
    meta_path = crop_dir / "crops.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    init_img = Image.new("RGB", (224, 224))
    for prompt in crop_prompts:
        pid = prompt["id"]
        baseline_path = crop_dir / "baselines" / f"{pid}.jpg"
        if not baseline_path.exists():
            baseline_path.parent.mkdir(parents=True, exist_ok=True)
            baseline_img = generate_image(
                pipeline, prompt["text"], init_img, num_steps, seed
            )
            baseline_img.save(baseline_path)
        else:
            baseline_img = load_image(str(baseline_path))

        crop_path = crop_dir / "crops" / f"{pid}.jpg"
        if pid not in meta or not crop_path.exists():
            box = crop_texture(baseline_img, crop_path)
            if box is None:
                print(f"No box selected for {pid}. Skipped.")
                continue
            meta[prompt["id"]] = {
                "text": prompt["text"],
                "baseline": str(baseline_path),
                "crop": str(crop_path),
                "box": box,
            }
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, indent=2))
    return meta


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
        DIR = Path("outputs")
        print(f"Starting experiment {self.name} on seed {self.seed}...")
        for prompt in self.category_config["prompts"]:
            print(f"\nRunning prompt: {prompt["text"]}")
            print("\nGenerating baseline...")
            baseline_path = (
                DIR
                / "baselines"
                / self.category_name
                / prompt["id"]
                / str(self.seed)
                / "baseline.jpg"
            )
            if not baseline_path.exists():
                baseline_path.parent.mkdir(parents=True, exist_ok=True)
                image = load_image(self.category_config["references"][0])
                generate_image(
                    pipeline, prompt["text"], image, self.num_steps, self.seed
                ).save(str(baseline_path))
            print("\nGenerating suppressed images...")
            for idx, image_path in enumerate(self.category_config["references"]):
                print(
                    f"\nImage n°{idx+1} out of {len(self.category_config["references"])}"
                )
                image = load_image(image_path)
                suppressed_path = (
                    DIR
                    / "suppressed"
                    / self.name
                    / self.category_name
                    / prompt["id"]
                    / str(self.seed)
                    / image_path.split("/")[-1]
                )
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
                ).save(str(suppressed_path))
        print("\nExperiment has been run entirely.\n")
