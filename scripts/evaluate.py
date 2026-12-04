import yaml
import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
from PIL import Image
from torchvision import models, transforms
from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


if __name__ == "__main__":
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
        print("\n=== Top configs (global mean) ===")
        print(
            full_df.groupby("exp_name")[
                ["delta_dino_tex", "delta_gram_dist", "delta_clip", "struct_sim"]
            ]
            .mean()
            .sort_values("delta_dino_tex")
            .round(4)
        )
