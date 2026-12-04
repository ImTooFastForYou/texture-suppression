import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

CSV_PATH = "results/results_all_experiments.csv"
OUT_DIR = Path("results/category_tests/plots")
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


df = pd.read_csv(CSV_PATH)
df[["mode", "schedule", "profile"]] = df["exp_name"].apply(parse_exp)
df["rel_sup_pct"] = (-df["delta_dino_tex"] / df["dino_tex_base"]) * 100
df["clip_ratio"] = (df["clip_sup"] / df["clip_base"]).clip(0, 1)
df["clean_success"] = (
    (df["rel_sup_pct"] >= 20.0)
    & (df["struct_sim"] >= 0.65)
    & (df["delta_clip"] >= -0.03)
)
df["composite"] = (
    (df["rel_sup_pct"] / 100.0).clip(lower=0)
    * df["struct_sim"].clip(lower=0)
    * df["clip_ratio"]
)

cfg = (
    df.groupby(["exp_name", "mode", "schedule", "profile"])
    .agg(
        rel_sup_pct=("rel_sup_pct", "mean"),
        delta_dino=("delta_dino_tex", "mean"),
        struct_sim=("struct_sim", "mean"),
        delta_clip=("delta_clip", "mean"),
        clean_rate=("clean_success", lambda x: x.mean() * 100),
        composite=("composite", "mean"),
    )
    .reset_index()
)

# ---------------------------------------------------------
# 1. PARETO CONFIGS (36 configs : Suppression vs Structure)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.5))
colors = {"sub": "#d95f02", "neg_cfg": "#1b9e77", "ortho": "#7570b3"}
markers = {"constant": "s", "window": "^", "quad": "o"}

ax.axvspan(15, 55, ymin=0.65, ymax=1.0, color="#e8f5e9", alpha=0.7, label="Target Zone")
ax.axhspan(0, 0.50, color="#ffebee", alpha=0.7, label="Collapse Zone")

for (m, s), grp in cfg.groupby(["mode", "schedule"]):
    ax.scatter(
        grp["rel_sup_pct"],
        grp["struct_sim"],
        c=colors[m],
        marker=markers[s],
        s=90,
        alpha=0.9,
        edgecolors="black",
        linewidths=0.6,
        label=f"{m} / {s}",
    )

to_label = [
    "sub_quad_all_uniform",
    "neg_cfg_quad_all_uniform",
    "sub_constant_up_only",
    "neg_cfg_window_all_uniform",
    "sub_window_all_uniform",
    "sub_constant_all_uniform",
    "sub_window_up_only",
]
for _, r in cfg[cfg["exp_name"].isin(to_label)].iterrows():
    ax.annotate(
        r["exp_name"],
        (r["rel_sup_pct"], r["struct_sim"]),
        textcoords="offset points",
        xytext=(6, 4),
        fontsize=8,
        fontweight="bold" if "quad_all" in r["exp_name"] else "normal",
    )

ax.set_xlabel("Mean relative reduction of texture (%)")
ax.set_ylabel("Structure preservation")
ax.set_title("Texture suppression vs Structure preservation (36 configurations)")
ax.set_ylim(0.15, 1.03)
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "1_pareto_configs.png", dpi=200)
plt.close()

# ---------------------------------------------------------
# 2. ABLATION (Mode / Schedule / Layer profile)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
no_ortho = df[df["mode"] != "ortho"]

panels = [
    (df, "mode", ["sub", "neg_cfg", "ortho"], "Attention injection mode"),
    (
        no_ortho,
        "schedule",
        ["constant", "window", "quad"],
        "Scheduler (without ortho)",
    ),
    (
        no_ortho,
        "profile",
        ["all_uniform", "down_mid", "up_only", "up_fine"],
        "Layer scaling (without ortho)",
    ),
]

for ax, (data, col, order, title) in zip(axes, panels):
    g = (
        data.groupby(col)
        .agg(
            rel_sup=("rel_sup_pct", "mean"),
            struct=("struct_sim", lambda x: x.mean() * 100),
        )
        .reindex(order)
    )
    x = np.arange(len(order))
    w = 0.36
    ax.bar(x - w / 2, g["rel_sup"], w, label="Texture suppression (%)", color="#d95f02")
    ax.bar(
        x + w / 2, g["struct"], w, label="Structure preservation (%)", color="#1b9e77"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=18, ha="right")
    ax.set_title(title)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

axes[0].legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "2_ablation_factors.png", dpi=200)
plt.close()

# ---------------------------------------------------------
# 3. HEATMAP CATEGORIES x CONFIGS
# ---------------------------------------------------------
top_configs = (
    cfg.sort_values("composite", ascending=False)["exp_name"].head(10).tolist()
)
piv_score = (
    df[df["exp_name"].isin(top_configs)]
    .pivot_table(
        index="category", columns="exp_name", values="composite", aggfunc="mean"
    )
    .reindex(columns=top_configs)
)
piv_sup = (
    df[df["exp_name"].isin(top_configs)]
    .pivot_table(
        index="category", columns="exp_name", values="rel_sup_pct", aggfunc="mean"
    )
    .reindex(columns=top_configs)
)
piv_str = (
    df[df["exp_name"].isin(top_configs)]
    .pivot_table(
        index="category", columns="exp_name", values="struct_sim", aggfunc="mean"
    )
    .reindex(columns=top_configs)
)

fig, ax = plt.subplots(figsize=(13, 5.5))
im = ax.imshow(piv_score.values, cmap="YlGn", aspect="auto")
ax.set_xticks(np.arange(len(top_configs)))
ax.set_xticklabels(top_configs, rotation=30, ha="right", fontsize=8)
ax.set_yticks(np.arange(len(piv_score.index)))
ax.set_yticklabels(piv_score.index, fontsize=10)

for i in range(len(piv_score.index)):
    for j in range(len(top_configs)):
        sup_v = piv_sup.values[i, j]
        str_v = piv_str.values[i, j]
        ax.text(
            j,
            i,
            f"-{sup_v:.0f}%\n(s={str_v:.2f})",
            ha="center",
            va="center",
            fontsize=7.5,
            color="black",
        )

plt.colorbar(im, ax=ax, label="Score (suppression × structure × CLIP)")
ax.set_title(
    "Top 10 configs per category : Texture suppression (%) and Structure preservation (s)"
)
plt.tight_layout()
plt.savefig(OUT_DIR / "3_heatmap_categories.png", dpi=200)
plt.close()

# ---------------------------------------------------------
# 4. CLEAN SUCCESS RATE PER CATEGORY
# ---------------------------------------------------------
cat_clean = (
    no_ortho.groupby("category")["clean_success"]
    .mean()
    .mul(100)
    .sort_values(ascending=True)
)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
bars = ax.barh(cat_clean.index, cat_clean.values, color="#386cb0")
for b in bars:
    ax.text(
        b.get_width() + 0.6,
        b.get_y() + b.get_height() / 2,
        f"{b.get_width():.1f}%",
        va="center",
    )
ax.set_xlabel("Clean suppression rate (%)")
ax.set_title("Clean suppression rate per category (without ortho)")
ax.set_xlim(0, max(cat_clean.values) + 6)
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(OUT_DIR / "4_clean_success_by_category.png", dpi=200)
plt.close()

# ---------------------------------------------------------
# 5. BEST IMAGE PER CATEGORY
# ---------------------------------------------------------
good_df = df[(df["struct_sim"] >= 0.65) & (df["delta_clip"] >= -0.03)]
best_rows = (
    good_df.sort_values("composite", ascending=False)
    .groupby("category")
    .first()
    .reset_index()
)

fig, axes = plt.subplots(len(best_rows), 3, figsize=(9, 2.8 * len(best_rows)))
for row_idx, r in best_rows.iterrows():
    base_p = (
        Path("outputs/category_tests/baselines")
        / r["category"]
        / r["prompt_id"]
        / str(r["seed"])
        / "baseline.jpg"
    )
    sup_p = (
        Path("outputs/category_tests/suppressed")
        / r["exp_name"]
        / r["category"]
        / r["prompt_id"]
        / str(r["seed"])
        / r["reference"]
    )
    ref_p = Path("dtd-r1.0.1/dtd/images") / r["category"] / r["reference"]

    for col_idx, (p, lbl) in enumerate(
        [
            (ref_p, f"Ref: {r['reference']}"),
            (base_p, f"Baseline ({r['category']}/{r['prompt_id']})"),
            (
                sup_p,
                f"{r['exp_name']}\n-{r['rel_sup_pct']:.0f}% | s={r['struct_sim']:.2f}",
            ),
        ]
    ):
        ax = axes[row_idx, col_idx]
        if p.exists():
            ax.imshow(Image.open(p))
        ax.set_title(lbl, fontsize=8)
        ax.axis("off")

plt.tight_layout()
plt.savefig(OUT_DIR / "5_contact_sheet_best.png", dpi=180)
plt.close()

print("Graphs saved in :", OUT_DIR.resolve())
