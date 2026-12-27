"""Gambar untuk manuskrip (label bahasa Inggris, 300 dpi). Jalan di CPU, hanya membaca
tabel kecil di outputs/ dan gambar prediksi yang sudah ada.

    python paper/make_figures.py

Hasil: paper/figures/fig1_workflow.png ... fig8_accuracy_speed.png

Sebagian saja:  python paper/make_figures.py compound thresholds
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.dacl10k_loader import ALL_CLASSES  # noqa: E402
from eval.robustness_levels import LEVELS, corrupt  # noqa: E402

OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "outputs"

MODELS = ["segformer", "unet_effnet", "deeplabv3", "yolov11"]
NAMES = {"segformer": "SegFormer", "unet_effnet": "UNet-EffNet",
         "deeplabv3": "DeepLabV3+", "yolov11": "YOLO11"}
COLORS = {"SegFormer": "#1f77b4", "UNet-EffNet": "#ff7f0e",
          "DeepLabV3+": "#2ca02c", "YOLO11": "#d62728"}
CORR_NAMES = {"gaussian_blur": "Gaussian blur", "motion_blur": "Motion blur",
              "gaussian_noise": "Gaussian noise", "low_light": "Low light",
              "jpeg": "JPEG compression", "haze": "Haze"}
LEVEL_LABELS = {"gaussian_blur": "σ (px)", "motion_blur": "kernel length (px)",
                "gaussian_noise": "σ (0–255)", "low_light": "intensity factor",
                "jpeg": "JPEG quality", "haze": "transmission"}
SHORT = {"gaussian_blur": "σ = {} px", "motion_blur": "length {} px", "gaussian_noise": "σ = {}",
         "low_light": "× {}", "jpeg": "quality {}", "haze": "t = {}"}
# warna kelas sama dengan eval/evaluate_internal.py
CLASS_COLORS = [(255,192,203),(178,223,138),(0,255,128),(0,0,255),(139,0,0),(255,140,0),
                (169,169,169),(207,52,118),(128,0,0),(246,124,104),(128,0,128),(128,128,0),
                (212,175,162),(253,191,111),(255,0,0),(123,211,247),(0,0,139),(0,128,0),(0,139,139)]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "legend.fontsize": 7.5, "savefig.dpi": 300})
MM = 1 / 25.4  # mm -> inch; AiC: 90 mm (1 kolom), 140 mm (1,5), 190 mm (2 kolom)


# File unggahan terpisah sesuai guide for authors AiC: grafik dan diagram sebagai PDF vektor
# (font tertanam), foto sebagai TIFF dengan lebar >= 2244 px (halaman penuh, 300 dpi).
SUBMIT = ROOT / "paper" / "figures_submit"
SUBMIT.mkdir(parents=True, exist_ok=True)
PHOTO = {"fig2", "fig3"}
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    key = name.split("_")[0]                      # fig1 ... fig8
    sub = SUBMIT / f"Figure_{key[3:]}"
    if key in PHOTO:
        fig.savefig(sub.with_suffix(".tif"), bbox_inches="tight", facecolor="white", dpi=600,
                    pil_kwargs={"compression": "tiff_lzw"})
    else:
        fig.savefig(sub.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("tersimpan", OUT / name, "dan", sub.name)


# ───────────── Fig. 1: alur studi ─────────────
def fig_workflow():
    fig, ax = plt.subplots(figsize=(190 * MM, 78 * MM))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec="#444444", lw=0.8))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=8, weight="bold")
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=6.8, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#444444"))

    box(0.5, 10, 19, 24, "Data", "DACL10k, 19 classes\n(13 damage, 6 objects)\nmulti-label masks\n\nsplit 6,328 / 791 / 791\n(fixed manifests)", "#e8f0fb")
    box(23, 10, 19.5, 24, "Training", "SegFormer-B2\nUNet-EfficientNet-B4\nDeepLabV3+ (ResNet-50)\nYOLO11m-seg\n\n× 3 seeds (42, 123, 456)\n= 12 runs", "#fdf1e3")
    tests = [("RQ1 Accuracy", "791 clean test images"),
             ("RQ2 Robustness", "6 corruptions × 5 severities"),
             ("RQ3 Transfer", "S2DS, corrosion (zero-shot)"),
             ("RQ4 Reliability", "seed consistency, leakage"),
             ("Speed", "one L4 GPU, input to masks")]
    for i, (t, b) in enumerate(tests):
        y = 34.5 - i * 7.6
        ax.add_patch(FancyBboxPatch((46, y), 26, 5.6, boxstyle="round,pad=0.25,rounding_size=1",
                                    fc="#eaf6ea", ec="#444444", lw=0.8))
        ax.text(47.2, y + 3.9, t, fontsize=7.4, weight="bold", va="center")
        ax.text(47.2, y + 1.6, b, fontsize=6.6, va="center")
        arrow(43, 22, 45.6, y + 2.8)
        arrow(72.4, y + 2.8, 75.6, 22)
    box(76, 10, 23.5, 24, "Statistics", "paired bootstrap\nover images\n(10,000 resamples)\nHolm correction\n\nclaim only if significant\nAND same sign in all\nthree seeds", "#f3e9f7")
    arrow(20, 22, 22.6, 22)
    ax.text(50, 0.5, "Model scores are means over three seeds; every model sees identical images in every test.",
            ha="center", fontsize=6.8, style="italic", color="#333333")
    save(fig, "fig1_workflow.png")


# ───────────── panel dari gambar prediksi yang sudah ada ─────────────
ROCKPOCKET_OLD, ROCKPOCKET_NEW = (128, 0, 0), (255, 215, 0)
ROWS = [(48, 594), (640, 1186), (1232, 1778)]
COLS = [(36, 582), (630, 1176), (1225, 1771), (1819, 2365)]


def load_panels():
    """Kembalikan input[4], label[4], pred[model][4] dari outputs/figures/<m>_predictions.png."""
    panels = {}
    for m in MODELS:
        im = cv2.imread(str(RES / "figures" / f"{m}_predictions.png"))[:, :, ::-1]
        panels[m] = [[im[r0:r1, c0:c1].copy() for (c0, c1) in COLS] for (r0, r1) in ROWS]
    for m in MODELS:   # rockpocket (128,0,0) hampir sama dengan graffiti (139,0,0): ganti kuning
        for r in (1, 2):
            for p_ in panels[m][r]:
                p_[(p_ == ROCKPOCKET_OLD).all(-1)] = ROCKPOCKET_NEW
    ref = panels[MODELS[0]]
    return ref[0], ref[1], {m: panels[m][2] for m in MODELS}


# ───────────── Fig. 2: contoh gangguan ─────────────
def fig_corruptions(inputs, index=0):
    img = cv2.resize(inputs[index], (512, 512), interpolation=cv2.INTER_AREA)
    cors = list(LEVELS)
    fig, ax = plt.subplots(len(cors), 6, figsize=(190 * MM, 200 * MM))
    for r, c in enumerate(cors):
        for s in range(6):
            a = ax[r, s]
            a.imshow(corrupt(img, c, s)); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if s == 0:
                a.set_ylabel(CORR_NAMES[c], fontsize=8)
            if r == 0:
                a.set_title("clean" if s == 0 else f"severity {s}", fontsize=8)
            if s > 0:
                a.text(0.5, -0.06, SHORT[c].format(LEVELS[c][s-1]), transform=a.transAxes,
                       ha="center", va="top", fontsize=6)
    fig.subplots_adjust(wspace=0.04, hspace=0.22)
    save(fig, "fig2_corruptions.png")


# ───────────── Fig. 3: contoh prediksi ─────────────
def fig_qualitative(inputs, labels, preds):
    rows = [("Image", inputs), ("Ground truth", labels)] + [(NAMES[m], preds[m]) for m in MODELS]
    n = len(inputs)
    fig, ax = plt.subplots(len(rows), n, figsize=(190 * MM, 300 * MM))
    for r, (name, ims) in enumerate(rows):
        for c in range(n):
            a = ax[r, c]
            a.imshow(ims[c]); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if c == 0:
                a.set_ylabel(name, fontsize=8.5)
    handles = [Patch(fc=np.array(col) / 255, ec="#555555", lw=0.3, label=cl)
               for cl, col in zip(ALL_CLASSES, [ROCKPOCKET_NEW if c == ROCKPOCKET_OLD else c
                                               for c in CLASS_COLORS])]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.005), handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(wspace=0.03, hspace=0.04, bottom=0.085)
    save(fig, "fig3_qualitative.png")


# ───────────── Fig. 4: akurasi vs kecepatan ─────────────
def fig_speed():
    s = pd.read_csv(RES / "results" / "benchmark_summary.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(90 * MM, 68 * MM))
    offs = {"segformer": (-8, 2), "unet_effnet": (8, -12), "deeplabv3": (0, 9), "yolov11": (6, 4)}
    for m in MODELS:
        n = NAMES[m]
        ax.errorbar(s.loc[m, "fps"], s.loc[m, "test_miou"], yerr=s.loc[m, "test_miou_sd"],
                    fmt="o", ms=6, color=COLORS[n], capsize=2.5, lw=1)
        ax.annotate(f"{n}\n{s.loc[m,'params_m']:.1f} M params", (s.loc[m, "fps"], s.loc[m, "test_miou"]),
                    textcoords="offset points", xytext=offs[m], fontsize=6.6,
                    ha="right" if offs[m][0] < 0 else ("center" if offs[m][0] == 0 else "left"))
    ax.axvline(30, color="#888888", ls="--", lw=0.8)
    ax.text(31, 0.336, "30 FPS", fontsize=6.5, color="#666666")
    ax.set_xscale("log"); ax.set_xlim(25, 200)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([30, 50, 100, 150]); ax.set_xticklabels(["30", "50", "100", "150"])
    ax.set_xlabel("FPS on NVIDIA L4 (batch 1, 512 px, log scale)")
    ax.set_ylabel("Test mIoU (mean ± SD, 3 seeds)")
    ax.set_ylim(0.33, 0.46); ax.grid(alpha=0.3, lw=0.5)
    save(fig, "fig8_accuracy_speed.png")


# ───────────── Fig. 5: kurva ketahanan ─────────────
def fig_robustness():
    t = pd.read_csv(RES / "robustness_levels" / "tables" / "robust_levels_summary.csv")
    clean = t[t.corruption == "clean"].set_index("model")
    fig, axes = plt.subplots(2, 3, figsize=(190 * MM, 118 * MM), sharey=True)
    for ax, c in zip(axes.flat, LEVELS):
        d = t[t.corruption == c]
        for n in COLORS:
            x = [0] + list(range(1, 6))
            dm = d[d.model == n].sort_values("level")
            y = [clean.loc[n, "miou"]] + list(dm.miou)
            lo = [clean.loc[n, "ci_lo"]] + list(dm.ci_lo)
            hi = [clean.loc[n, "ci_hi"]] + list(dm.ci_hi)
            ax.plot(x, y, "-o", ms=3, lw=1.2, color=COLORS[n], label=n)
            ax.fill_between(x, lo, hi, color=COLORS[n], alpha=0.15, lw=0)
        title = CORR_NAMES[c] + (" †" if c == "gaussian_noise" else "")
        ax.set_title(title)
        ax.set_xticks(range(6))
        ax.set_xticklabels(["clean"] + [str(v) for v in LEVELS[c]], fontsize=7)
        ax.set_xlabel(LEVEL_LABELS[c])
        ax.grid(alpha=0.3, lw=0.5); ax.set_ylim(0, 0.48)
    for ax in axes[:, 0]:
        ax.set_ylabel("mIoU")
    axes[1, 2].legend(loc="lower left", frameon=False, ncol=2)
    fig.text(0.01, -0.01, "† YOLO11 was trained without noise augmentation. Bands: 95% bootstrap intervals over images; lines: mean of three seeds.",
             fontsize=6.6, style="italic")
    fig.tight_layout()
    save(fig, "fig4_robustness_curves.png")


# ───────────── Fig. 6: uji eksternal ─────────────
def fig_external():
    t = pd.read_csv(RES / "external" / "tables_tuned_3seed" / "summary.csv")
    pairs = [("4 shared classes", "DACL10k (4 kelas)", "S2DS (4 kelas)", "S2DS"),
             ("Rust / corrosion", "DACL10k (rust)", "Korosi (rust)", "Corrosion dataset")]
    fig, axes = plt.subplots(1, 2, figsize=(140 * MM, 62 * MM), sharey=False)
    for ax, (title, src, ext, ext_name) in zip(axes, pairs):
        for k, (test, lab, mk) in enumerate([(src, "DACL10k test", "o"), (ext, ext_name, "s")]):
            d = t[t.test == test].set_index("model")
            for i, m in enumerate(MODELS):
                x = i + (k - 0.5) * 0.3
                r = d.loc[m]
                ax.errorbar(x, r.iou, yerr=[[r.iou - r.iou_lo], [r.iou_hi - r.iou]], fmt=mk,
                            color=COLORS[NAMES[m]], mfc="white" if k else COLORS[NAMES[m]],
                            ms=5, capsize=2, lw=1)
        ax.set_xticks(range(4)); ax.set_xticklabels([NAMES[m] for m in MODELS], rotation=15)
        ax.set_title(title); ax.grid(alpha=0.3, lw=0.5, axis="y")
        ax.set_ylabel("IoU (tuned thresholds)")
        ax.plot([], [], "o", color="#555555", label="DACL10k test (filled)")
        ax.plot([], [], "s", color="#555555", mfc="white", label=f"{ext_name} (open)")
        ax.legend(frameon=False, loc="lower left")
    axes[0].set_ylim(0.28, 0.52); axes[1].set_ylim(0.32, 0.66)
    fig.tight_layout()
    save(fig, "fig6_external.png")


# ───────────── Fig. 5: gangguan gabungan + kerusakan kritis terlewat ─────────────
COMPOUND_NAMES = {"motion+jpeg": "Motion blur + JPEG", "dark+noise": "Low light + noise",
                  "motion+dark+jpeg": "Motion blur + low light + JPEG"}


def fig_compound():
    t = pd.read_csv(RES / "robustness_compound" / "tables" / "compound_summary.csv")
    cr = pd.read_csv(RES / "critical_damage" / "critical_summary.csv")
    fig, axes = plt.subplots(2, 3, figsize=(190 * MM, 112 * MM), sharey="row")
    for j, (c, title) in enumerate(COMPOUND_NAMES.items()):
        for n in COLORS:
            cl = t[(t.gabungan == "clean") & (t.model == n)].iloc[0]
            d = t[(t.gabungan == c) & (t.model == n)].sort_values("level")
            x = [0, 1, 2, 3]
            ax = axes[0, j]
            ax.plot(x, [cl.miou] + list(d.miou), "-o", ms=3, lw=1.2, color=COLORS[n], label=n)
            ax.fill_between(x, [cl.ci_lo] + list(d.ci_lo), [cl.ci_hi] + list(d.ci_hi),
                            color=COLORS[n], alpha=0.15, lw=0)
            ax.plot(x, [cl.miou] + list(d.miou_komponen_terburuk), ":", lw=1.0,
                    color=COLORS[n])
            k0 = cr[(cr.kondisi == "bersih") & (cr.model == n)].iloc[0]
            k = cr[(cr.kondisi == c) & (cr.model == n)].sort_values("level")
            ax = axes[1, j]
            ax.plot(x, [k0.miss_gambar] + list(k.miss_gambar), "-o", ms=3, lw=1.2,
                    color=COLORS[n])
            ax.fill_between(x, [k0.ci_lo] + list(k.ci_lo), [k0.ci_hi] + list(k.ci_hi),
                            color=COLORS[n], alpha=0.15, lw=0)
        axes[0, j].set_title(title + (" †" if c == "dark+noise" else ""))
        for ax in axes[:, j]:
            ax.set_xticks(range(4)); ax.set_xticklabels(["clean", "1", "2", "3"])
            ax.grid(alpha=0.3, lw=0.5)
        axes[1, j].set_xlabel("severity level of each component")
    axes[0, 0].set_ylabel("mIoU"); axes[0, 0].set_ylim(0, 0.48)
    axes[1, 0].set_ylabel("Zero-overlap miss rate,\ncritical damage")
    axes[1, 0].set_ylim(0, 1.02)
    axes[0, 0].plot([], [], ":", color="#555555", lw=1.0, label="worst single component")
    axes[0, 0].legend(loc="lower left", frameon=False, ncol=1, fontsize=6.6)
    fig.text(0.01, -0.01, "Solid: compound corruption; dotted: worst of its components applied "
             "alone at the same level. Bands: 95% bootstrap intervals; lines: mean of three "
             "seeds. † YOLO11 was trained without noise augmentation.",
             fontsize=6.4, style="italic")
    fig.tight_layout()
    save(fig, "fig5_compound.png")


# ───────────── Fig. 7: kurva ambang ─────────────
def fig_thresholds():
    from eval.threshold_curve import iou_curve
    panels = [("dacl10k", None, "DACL10k test, 19 classes"),
              ("s2ds", None, "S2DS, 4 shared classes"),
              ("corrosion", ["rust"], "Corrosion dataset, rust")]
    fig, axes = plt.subplots(1, 3, figsize=(190 * MM, 60 * MM))
    folder = RES / "threshold_curve"
    for ax, (ds, cls, title) in zip(axes, panels):
        for m in MODELS:
            ys = []
            for s in ["", "_s123", "_s456"]:
                z = np.load(folder / f"sums_{m}{s}.npz")
                th = z["thresholds"]
                classes = [str(c) for c in z[f"{ds}__classes"]]
                y, _ = iou_curve(z, ds, cls or classes)
                ys.append(y)
            ys = np.array(ys)
            n = NAMES[m]
            ax.plot(th, ys.mean(0), lw=1.2, color=COLORS[n], label=n)
            ax.fill_between(th, ys.min(0), ys.max(0), color=COLORS[n], alpha=0.15, lw=0)
        for v, ls in ((0.5, "--"), (0.25, ":")):
            ax.axvline(v, color="#888888", ls=ls, lw=0.8)
        ax.set_title(title); ax.set_xlabel("threshold"); ax.grid(alpha=0.3, lw=0.5)
        ax.set_xlim(0.05, 0.90)
    axes[0].set_ylabel("IoU")
    axes[0].legend(loc="lower left", frameon=False)
    fig.text(0.01, -0.03, "Lines: mean of three seeds; bands: range over seeds. Dashed: default "
             "threshold 0.5 (PyTorch models); dotted: default confidence 0.25 (YOLO11).",
             fontsize=6.4, style="italic")
    fig.tight_layout()
    save(fig, "fig7_thresholds.png")


if __name__ == "__main__":
    only = set(sys.argv[1:])
    run = lambda name: not only or name in only  # noqa: E731
    if run("workflow"):
        fig_workflow()
    if run("corruptions") or run("qualitative"):
        inputs, labels, preds = load_panels()
        fig_corruptions(inputs)
        fig_qualitative(inputs, labels, preds)
    for name, f in [("speed", fig_speed), ("robustness", fig_robustness),
                    ("compound", fig_compound), ("external", fig_external),
                    ("thresholds", fig_thresholds)]:
        if run(name):
            f()
