import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from PIL import Image

CROP_CSV = "results/cropped_texture/results_crop_experiments.csv"
DTD_CSV = "results/category_tests/results_all_experiments.csv"
CROP_DIR = Path("outputs/cropped_texture")
OUT_DIR = Path("results/cropped_texture/plots_crop")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_exp(name):
    for m in ["neg_cfg", "sub", "ortho"]:
        if name.startswith(m + "_"):
            rest = name[len(m) + 1 :]
            for s in ["constant", "window", "quad"]:
                if rest.startswith(s + "_"):
                    p = rest[len(s) + 1 :]
                    return pd.Series([m, s, p])
    return pd.Series([None, None, None])


df = pd.read_csv(CROP_CSV)
df[["mode", "schedule", "profile"]] = df["exp_name"].apply(parse_exp)
df["inbox_drop"] = 1.0 - df["inbox_sim"]
df["rel_sup_pct"] = (-df["delta_dino_tex"] / df["dino_tex_base"]) * 100

cfg = (
    df.groupby(["exp_name", "mode", "schedule", "profile"])
    .agg(
        inbox_drop=("inbox_drop", "mean"),
        inbox_sim=("inbox_sim", "mean"),
        outbox_sim=("outbox_sim", "mean"),
        selectivity=("selectivity", "mean"),
        delta_dino=("delta_dino_tex", "mean"),
        struct_sim=("struct_sim", "mean"),
        delta_clip=("delta_clip", "mean"),
    )
    .reset_index()
)

# ---------------------------------------------------------
# 1. PARETO SPATIAL : Suppression in-box (1 - inbox_sim) vs Preservation out-of-box
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.5))
colors = {"sub": "#d95f02", "neg_cfg": "#1b9e77"}
markers = {"constant": "s", "window": "^", "quad": "o"}

# Diagonal selectivity = 0 (uniform destruction inside = outside)
x_line = np.linspace(0, 0.85, 100)
ax.plot(
    x_line,
    1 - x_line,
    linestyle="--",
    color="gray",
    alpha=0.7,
    label="Selectivity = 0 (outbox = inbox)",
)
ax.fill_between(x_line, 1 - x_line, 1.05, color="#e8f5e9", alpha=0.35)

for (m, s), grp in cfg.groupby(["mode", "schedule"]):
    ax.scatter(
        grp["inbox_drop"],
        grp["outbox_sim"],
        c=colors[m],
        marker=markers[s],
        s=95,
        alpha=0.9,
        edgecolors="black",
        linewidths=0.6,
        label=f"{m} / {s}",
    )

to_label = [
    "neg_cfg_window_down_mid",
    "neg_cfg_window_all_uniform",
    "sub_quad_all_uniform",
    "neg_cfg_quad_all_uniform",
    "neg_cfg_window_up_only",
    "sub_constant_all_uniform",
    "neg_cfg_constant_all_uniform",
]
for _, r in cfg[cfg["exp_name"].isin(to_label)].iterrows():
    ax.annotate(
        (
            f"{r['exp_name']} (+{r['selectivity']:.2f})"
            if r["selectivity"] >= 0
            else r["exp_name"]
        ),
        (r["inbox_drop"], r["outbox_sim"]),
        textcoords="offset points",
        xytext=(6, 4),
        fontsize=8,
        fontweight="bold" if r["selectivity"] > 0.15 else "normal",
    )

ax.set_xlabel("Suppression inside the crop : inbox_sim")
ax.set_ylabel("Preservation outside the crop : outbox_sim ")
ax.set_title("Self-Crop : Localized suppression  vs Outside preservation (24 configs)")
ax.set_xlim(0.0, 0.80)
ax.set_ylim(0.25, 1.02)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "1_selfcrop_pareto_spatial.png", dpi=200)
plt.close()

# ---------------------------------------------------------
# 2. ABLATION (Mode / Schedule / Layer profile)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
panels = [
    ("mode", ["sub", "neg_cfg"], "Attention Injection mode"),
    ("schedule", ["constant", "window", "quad"], "Schedule"),
    ("profile", ["all_uniform", "down_mid", "up_only", "up_fine"], "Layer scaling"),
]
for ax, (col, order, title) in zip(axes, panels):
    g = (
        df.groupby(col)[["inbox_drop", "outbox_sim", "selectivity"]]
        .mean()
        .reindex(order)
    )
    x = np.arange(len(order))
    w = 0.26
    ax.bar(
        x - w, g["inbox_drop"], w, label="1 - inbox_sim (suppression)", color="#d95f02"
    )
    ax.bar(x, g["outbox_sim"], w, label="outbox_sim (preservation)", color="#1b9e77")
    ax.bar(x + w, g["selectivity"], w, label="Selectivity (out - in)", color="#386cb0")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=18, ha="right")
    ax.set_title(title)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

axes[0].legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "2_selfcrop_ablation.png", dpi=200)
plt.close()

# ---------------------------------------------------------
# 3. COMPARISON DTD vs SELF-CROP
# ---------------------------------------------------------
if Path(DTD_CSV).exists():
    dtd = pd.read_csv(DTD_CSV)
    dtd[["mode", "schedule", "profile"]] = dtd["exp_name"].apply(parse_exp)
    dtd_24 = (
        dtd[dtd["mode"] != "ortho"]
        .groupby("exp_name")[["delta_dino_tex", "struct_sim"]]
        .mean()
    )
    crop_24 = df.groupby("exp_name")[["delta_dino_tex", "struct_sim"]].mean()
    m = dtd_24.join(crop_24, lsuffix="_dtd", rsuffix="_crop")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, col, label in [
        (axes[0], "delta_dino_tex", "delta_dino_tex"),
        (axes[1], "struct_sim", "struct_sim"),
    ]:
        rho = m[f"{col}_dtd"].corr(m[f"{col}_crop"], method="spearman")
        ax.scatter(
            m[f"{col}_dtd"],
            m[f"{col}_crop"],
            s=70,
            color="#386cb0",
            edgecolors="black",
            alpha=0.85,
        )
        lims = [
            min(m[f"{col}_dtd"].min(), m[f"{col}_crop"].min()),
            max(m[f"{col}_dtd"].max(), m[f"{col}_crop"].max()),
        ]
        ax.plot(lims, lims, "--", color="gray", alpha=0.6)
        ax.set_xlabel(f"DTD — {label}")
        ax.set_ylabel(f"Self-Crop — {label}")
        ax.set_title(f"Correlation DTD vs Self-Crop (Spearman ρ = {rho:.3f})")
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "3_dtd_vs_selfcrop.png", dpi=200)
    plt.close()

# ---------------------------------------------------------
# 4. PANELS OF THE 12 SCENES
# ---------------------------------------------------------
meta = json.loads((CROP_DIR / "crops.json").read_text())
compare_configs = [
    "sub_quad_all_uniform",
    "neg_cfg_quad_all_uniform",
    "neg_cfg_window_down_mid",
    "neg_cfg_window_all_uniform",
    "sub_constant_all_uniform",
]
pids = sorted(meta.keys())

for page_idx, chunk in enumerate([pids[:6], pids[6:]], start=1):
    if not chunk:
        continue
    ncols = 2 + len(compare_configs)
    fig, axes = plt.subplots(len(chunk), ncols, figsize=(2.7 * ncols, 2.8 * len(chunk)))
    if len(chunk) == 1:
        axes = np.expand_dims(axes, 0)

    for r_idx, pid in enumerate(chunk):
        item = meta[pid]
        box = item["box"]["coords"] if isinstance(item["box"], dict) else item["box"]
        x1, y1, x2, y2 = box

        # Col 0 : Baseline with red box for the crop
        ax = axes[r_idx, 0]
        ax.imshow(Image.open(item["baseline"]).convert("RGB"))
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=2.2, edgecolor="red", facecolor="none"
        )
        ax.add_patch(rect)
        ax.set_title(f"{pid}\n(baseline + crop)", fontsize=8, fontweight="bold")
        ax.axis("off")

        # Col 1 : The crop
        ax = axes[r_idx, 1]
        ax.imshow(Image.open(item["crop"]).convert("RGB"))
        ax.set_title("Reference crop", fontsize=8)
        ax.axis("off")

        # Next Cols : 5 configs compared
        for c_idx, exp_name in enumerate(compare_configs, start=2):
            ax = axes[r_idx, c_idx]
            sup_p = CROP_DIR / "suppressed" / exp_name / f"{pid}.jpg"
            row = df[(df["prompt_id"] == pid) & (df["exp_name"] == exp_name)]
            if sup_p.exists():
                ax.imshow(Image.open(sup_p).convert("RGB"))
            if not row.empty:
                r0 = row.iloc[0]
                short = exp_name.replace("all_uniform", "all").replace(
                    "neg_cfg", "ncfg"
                )
                ax.set_title(
                    f"{short}\nin={r0['inbox_sim']:.2f} out={r0['outbox_sim']:.2f} (Δ={r0['selectivity']:+.2f})",
                    fontsize=7,
                )
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT_DIR / f"4_contact_sheet_page{page_idx}.png", dpi=170)
    plt.close()

print("Graphs and panels saved in :", OUT_DIR.resolve())
