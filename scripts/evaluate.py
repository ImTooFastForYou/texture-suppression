import yaml
import json
import math
import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
from PIL import Image
from torchvision import models, transforms
from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_ON_CROP = True


# =======================================
# TEXTURE CATEGORY EVALUATOR
# =======================================


class TextureEvaluator:
    def __init__(self):
        self.dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE).eval()

        self.clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip = (
            CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
        )

        self.vgg = (
            models.vgg19(weights=models.VGG19_Weights.DEFAULT)
            .features[:21]
            .to(DEVICE)
            .eval()
        )
        self.gram_layers = {1, 6, 11, 20}
        self.vgg_tf = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    @torch.no_grad()
    def _dino_features(self, img: Image.Image):
        inputs = self.dino_proc(images=img, return_tensors="pt").to(DEVICE)
        out = self.dino(**inputs).last_hidden_state[0]  # [1 + N_patches, D]
        cls_emb = F.normalize(out[0], dim=-1)
        patch_embs = F.normalize(out[1:], dim=-1)
        return cls_emb, patch_embs

    @torch.no_grad()
    def dino_patch_similarity(
        self, gen_img: Image.Image, ref_img: Image.Image, top_frac=0.2
    ):
        _, gen_patches = self._dino_features(gen_img)
        _, ref_patches = self._dino_features(ref_img)

        ref_vec = F.normalize(ref_patches.mean(dim=0), dim=-1)
        sims = gen_patches @ ref_vec  # [N_patches]
        k = max(1, int(len(sims) * top_frac))
        return torch.topk(sims, k).values.mean().item()

    @torch.no_grad()
    def dino_structure_similarity(self, base_img: Image.Image, sup_img: Image.Image):
        base_cls, _ = self._dino_features(base_img)
        sup_cls, _ = self._dino_features(sup_img)
        return (base_cls @ sup_cls).item()

    @torch.no_grad()
    def clip_score(self, img: Image.Image, prompt: str):
        inputs = self.clip_proc(
            text=[prompt],
            images=img,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(DEVICE)
        out = self.clip(**inputs)
        img_emb = F.normalize(out.image_embeds, dim=-1)
        txt_emb = F.normalize(out.text_embeds, dim=-1)
        return (img_emb @ txt_emb.T).item()

    @torch.no_grad()
    def _gram_matrices(self, img: Image.Image):
        x = self.vgg_tf(img).unsqueeze(0).to(DEVICE)
        grams = []
        for idx, layer in enumerate(self.vgg):
            x = layer(x)
            if idx in self.gram_layers:
                b, c, h, w = x.shape
                feat = x.view(c, h * w)
                gram = (feat @ feat.T) / (c * h * w)
                grams.append(gram)
        return grams

    @torch.no_grad()
    def vgg_gram_distance(self, gen_img: Image.Image, ref_img: Image.Image):
        g_gen = self._gram_matrices(gen_img)
        g_ref = self._gram_matrices(ref_img)
        return sum(F.mse_loss(a, b).item() for a, b in zip(g_gen, g_ref))


def evaluate_experiment(
    evaluator,
    config_path,
    outputs_root,
    exp_name="default",
    csv_out="metrics.csv",
    baselines_root="outputs/category_tests/baselines",
):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    rows = []
    root = Path(outputs_root)

    for category, cat_cfg in config["categories"].items():
        ref_map = {Path(p).name: Path(p) for p in cat_cfg["references"]}
        prompt_map = {p["id"]: p["text"] for p in cat_cfg["prompts"]}

        for prompt_id, prompt_text in prompt_map.items():
            sup_root = root / category / prompt_id
            base_root = Path(baselines_root) / category / prompt_id
            if not sup_root.exists():
                continue

            for seed_dir in sorted(sup_root.iterdir()):
                if not seed_dir.is_dir():
                    continue
                seed = seed_dir.name
                base_path = base_root / seed / "baseline.jpg"
                if not base_path.exists():
                    continue
                base_img = Image.open(base_path).convert("RGB")
                base_clip = evaluator.clip_score(base_img, prompt_text)

                for sup_path in sorted(seed_dir.glob("*.jpg")):
                    ref_path = ref_map.get(sup_path.name)
                    if ref_path is None or not ref_path.exists():
                        continue

                    sup_img = Image.open(sup_path).convert("RGB")
                    ref_img = Image.open(ref_path).convert("RGB")

                    base_dino = evaluator.dino_patch_similarity(base_img, ref_img)
                    sup_dino = evaluator.dino_patch_similarity(sup_img, ref_img)
                    base_gram = evaluator.vgg_gram_distance(base_img, ref_img)
                    sup_gram = evaluator.vgg_gram_distance(sup_img, ref_img)
                    sup_clip = evaluator.clip_score(sup_img, prompt_text)
                    struct_sim = evaluator.dino_structure_similarity(base_img, sup_img)

                    rows.append(
                        {
                            "exp_name": exp_name,
                            "category": category,
                            "prompt_id": prompt_id,
                            "seed": seed,
                            "reference": sup_path.name,
                            "dino_tex_base": base_dino,
                            "dino_tex_sup": sup_dino,
                            "delta_dino_tex": sup_dino - base_dino,
                            "gram_dist_base": base_gram,
                            "gram_dist_sup": sup_gram,
                            "delta_gram_dist": sup_gram - base_gram,
                            "clip_base": base_clip,
                            "clip_sup": sup_clip,
                            "delta_clip": sup_clip - base_clip,
                            "struct_sim": struct_sim,
                        }
                    )

    df = pd.DataFrame(rows)
    if not df.empty:
        Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_out, index=False)
        summary = df.groupby(["exp_name", "category"])[
            ["delta_dino_tex", "delta_gram_dist", "delta_clip", "struct_sim"]
        ].mean()
        print(f"\n=== {exp_name} ===")
        print(summary.round(4))
    else:
        print("No pair baseline/suppressed found in", outputs_root)
    return df


# =======================================
# TEXTURE CROPPING EVALUATOR
# =======================================


class SelfCropEvaluator:
    def __init__(self):
        self.dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE).eval()

        self.clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip = (
            CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
        )

        self.vgg = (
            models.vgg19(weights=models.VGG19_Weights.DEFAULT)
            .features[:21]
            .to(DEVICE)
            .eval()
        )
        self.gram_layers = {1, 6, 11, 20}
        self.vgg_tf = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        self._baseline_cache = {}

    @torch.no_grad()
    def _dino_features(self, img: Image.Image, aligned_grid=False):
        if aligned_grid:
            img_224 = img.resize((224, 224), Image.BICUBIC)
            inputs = self.dino_proc(
                images=img_224,
                do_resize=False,
                do_center_crop=False,
                return_tensors="pt",
            ).to(DEVICE)
        else:
            inputs = self.dino_proc(images=img, return_tensors="pt").to(DEVICE)
        out = self.dino(**inputs).last_hidden_state[0]
        cls_emb = F.normalize(out[0], dim=-1)
        patch_embs = F.normalize(out[1:], dim=-1)
        return cls_emb, patch_embs

    @staticmethod
    def topk_patch_similarity(
        gen_patches: torch.Tensor, ref_vec: torch.Tensor, top_frac=0.2
    ):
        sims = gen_patches @ ref_vec
        k = max(1, int(len(sims) * top_frac))
        return torch.topk(sims, k).values.mean().item()

    @staticmethod
    def outbox_patch_similarity(
        base_patches: torch.Tensor, sup_patches: torch.Tensor, box, img_size
    ):
        w, h = img_size
        x1, y1, x2, y2 = box
        nx1, ny1, nx2, ny2 = x1 / w, y1 / h, x2 / w, y2 / h

        grid = int(math.isqrt(base_patches.shape[0]))
        out_indices = [
            r * grid + c
            for r in range(grid)
            for c in range(grid)
            if not (nx1 <= (c + 0.5) / grid <= nx2 and ny1 <= (r + 0.5) / grid <= ny2)
        ]
        if not out_indices:
            return float("nan")

        idx = torch.tensor(out_indices, device=base_patches.device)
        return (base_patches[idx] * sup_patches[idx]).sum(dim=-1).mean().item()

    @torch.no_grad()
    def clip_score(self, img: Image.Image, prompt: str):
        inputs = self.clip_proc(
            text=[prompt],
            images=img,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(DEVICE)
        out = self.clip(**inputs)
        img_emb = F.normalize(out.image_embeds, dim=-1)
        txt_emb = F.normalize(out.text_embeds, dim=-1)
        return (img_emb @ txt_emb.T).item()

    @torch.no_grad()
    def _gram_matrices(self, img: Image.Image):
        x = self.vgg_tf(img).unsqueeze(0).to(DEVICE)
        grams = []
        for idx, layer in enumerate(self.vgg):
            x = layer(x)
            if idx in self.gram_layers:
                _, c, h, w = x.shape
                feat = x.view(c, h * w)
                grams.append((feat @ feat.T) / (c * h * w))
        return grams

    @staticmethod
    def vgg_gram_distance(g_a, g_b):
        return sum(F.mse_loss(a, b).item() for a, b in zip(g_a, g_b))

    def get_baseline_features(self, pid: str, item: dict):
        if pid in self._baseline_cache:
            return self._baseline_cache[pid]

        box = item["box"]
        if isinstance(box, dict) and "coords" in box:
            box = box["coords"]

        base_img = Image.open(item["baseline"]).convert("RGB")
        crop_img = Image.open(item["crop"]).convert("RGB")

        base_cls, base_patches = self._dino_features(base_img, aligned_grid=True)
        _, ref_patches = self._dino_features(crop_img, aligned_grid=False)
        ref_vec = F.normalize(ref_patches.mean(dim=0), dim=-1)

        data = {
            "text": item["text"],
            "box": box,
            "img_size": base_img.size,
            "base_cls": base_cls,
            "base_patches": base_patches,
            "ref_vec": ref_vec,
            "dino_tex_base": self.topk_patch_similarity(base_patches, ref_vec),
            "clip_base": self.clip_score(base_img, item["text"]),
            "ref_gram": self._gram_matrices(crop_img),
        }
        self._baseline_cache[pid] = data
        return data


def evaluate_experiment(
    evaluator: SelfCropEvaluator,
    meta_path,
    outputs_root,
    exp_name="default",
    csv_out="metrics_crop.csv",
):
    meta = json.loads(Path(meta_path).read_text())
    root = Path(outputs_root)
    rows = []

    for pid, item in meta.items():
        sup_path = root / f"{pid}.jpg"
        if not sup_path.exists():
            continue

        base = evaluator.get_baseline_features(pid, item)
        sup_img = Image.open(sup_path).convert("RGB")
        sup_cls, sup_patches = evaluator._dino_features(sup_img, aligned_grid=True)

        sup_inbox_img = sup_img.crop(tuple(base["box"]))
        _, sup_inbox_patches = evaluator._dino_features(
            sup_inbox_img, aligned_grid=False
        )
        sup_inbox_vec = F.normalize(sup_inbox_patches.mean(dim=0), dim=-1)

        inbox_sim = (sup_inbox_vec @ base["ref_vec"]).item()
        outbox_sim = evaluator.outbox_patch_similarity(
            base["base_patches"], sup_patches, base["box"], base["img_size"]
        )
        dino_tex_sup = evaluator.topk_patch_similarity(sup_patches, base["ref_vec"])
        struct_sim = (base["base_cls"] @ sup_cls).item()
        clip_sup = evaluator.clip_score(sup_img, base["text"])
        inbox_gram_dist = evaluator.vgg_gram_distance(
            evaluator._gram_matrices(sup_inbox_img), base["ref_gram"]
        )

        rows.append(
            {
                "exp_name": exp_name,
                "prompt_id": pid,
                "dino_tex_base": base["dino_tex_base"],
                "dino_tex_sup": dino_tex_sup,
                "delta_dino_tex": dino_tex_sup - base["dino_tex_base"],
                "inbox_sim": inbox_sim,
                "outbox_sim": outbox_sim,
                "selectivity": outbox_sim - inbox_sim,
                "inbox_gram_dist": inbox_gram_dist,
                "clip_base": base["clip_base"],
                "clip_sup": clip_sup,
                "delta_clip": clip_sup - base["clip_base"],
                "struct_sim": struct_sim,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_out, index=False)
        summary = df[
            [
                "delta_dino_tex",
                "inbox_sim",
                "outbox_sim",
                "selectivity",
                "struct_sim",
                "delta_clip",
            ]
        ].mean()
        print(f"\n=== {exp_name} ({len(df)} images) ===")
        print(summary.round(4).to_string())
    else:
        print("No suppressed images found in", outputs_root)
    return df


# =======================================
# RUN MAIN
# =======================================


if __name__ == "__main__":
    if EVAL_ON_CROP:
        evaluator = SelfCropEvaluator()
        crop_dir = Path("outputs/cropped_texture")
        all_dfs = []

        for exp_dir in sorted((crop_dir / "suppressed").iterdir()):
            if not exp_dir.is_dir():
                continue
            df = evaluate_experiment(
                evaluator=evaluator,
                meta_path=crop_dir / "crops.json",
                outputs_root=exp_dir,
                exp_name=exp_dir.name,
                csv_out=f"results/cropped_texture/crop_per_exp/results_{exp_dir.name}.csv",
            )
            if not df.empty:
                all_dfs.append(df)

        if all_dfs:
            full_df = pd.concat(all_dfs, ignore_index=True)
            Path("results").mkdir(exist_ok=True)
            full_df.to_csv(
                "results/cropped_texture/results_crop_experiments.csv", index=False
            )
            print("\n=== Top configs Self-Crop ===")
            print(
                full_df.groupby("exp_name")[
                    [
                        "delta_dino_tex",
                        "inbox_sim",
                        "outbox_sim",
                        "selectivity",
                        "struct_sim",
                        "delta_clip",
                    ]
                ]
                .mean()
                .sort_values("selectivity", ascending=False)
                .round(4)
                .to_string()
            )
    else:
        evaluator = TextureEvaluator()
        all_dfs = []
        for exp_dir in sorted(Path("outputs/category_tests/suppressed").iterdir()):
            if not exp_dir.is_dir():
                continue
            df = evaluate_experiment(
                evaluator=evaluator,
                config_path="configs/experiments.yaml",
                outputs_root=exp_dir,
                exp_name=exp_dir.name,
                csv_out=f"results/category_tests/per_exp/results_{exp_dir.name}.csv",
                baselines_root="outputs/category_tests/baselines",
            )
            if not df.empty:
                all_dfs.append(df)

        if all_dfs:
            full_df = pd.concat(all_dfs, ignore_index=True)
            Path("results").mkdir(exist_ok=True)
            full_df.to_csv(
                "results/category_tests/results_all_experiments.csv", index=False
            )
            print("\n=== Top configs Texture Category ===")
            print(
                full_df.groupby("exp_name")[
                    ["delta_dino_tex", "delta_gram_dist", "delta_clip", "struct_sim"]
                ]
                .mean()
                .sort_values("delta_dino_tex")
                .round(4)
            )
