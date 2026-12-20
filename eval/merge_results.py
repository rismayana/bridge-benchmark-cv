"""
merge_results.py
=================
TAHAP 4 — Gabungkan hasil benchmark lintas model.

**Dijalankan MANUAL, SATU KALI, oleh akun master saja** — setelah SEMUA
model (segformer, deeplabv3, unet_effnet, unet_resnet, yolov8, yolov11)
selesai training + evaluasi. Tidak ada notebook individual yang boleh
memanggil script ini otomatis di akhir training-nya sendiri — supaya
tidak ada 2 proses yang menulis file gabungan secara bersamaan.

Input : outputs/<model_name>/final_summary.json  (satu per model,
        ditulis notebook masing-masing model — lihat TAHAP 4)
Output: outputs/results/benchmark_summary.csv
        outputs/figures/benchmark_miou_comparison.png

Usage:
    python eval/merge_results.py
"""

import json
from pathlib import Path

import pandas as pd

OUTPUTS_DIR   = Path("outputs")
RESULTS_DIR   = OUTPUTS_DIR / "results"
FIGURES_DIR   = OUTPUTS_DIR / "figures"

EXPECTED_MODELS = [
    "segformer", "deeplabv3", "unet_effnet", "unet_resnet",
    "yolov8", "yolov11",
]

COLOR_MAP = {
    "segformer"   : "#8b5cf6",
    "deeplabv3"   : "#10b981",
    "unet_effnet" : "#34d399",
    "unet_resnet" : "#6ee7b7",
    "yolov8"      : "#3b82f6",
    "yolov11"     : "#60a5fa",
}


def load_summaries() -> dict:
    """Baca outputs/<model>/final_summary.json untuk tiap model yang
    sudah ada hasilnya. Model yang belum selesai di-skip dengan warning."""
    summaries = {}
    for model_name in EXPECTED_MODELS:
        path = OUTPUTS_DIR / model_name / "final_summary.json"
        if not path.exists():
            print(f"  [SKIP] {model_name}: {path} belum ada (belum selesai evaluasi)")
            continue
        with open(path, "r", encoding="utf-8") as f:
            summaries[model_name] = json.load(f)
        print(f"  [OK]   {model_name}: {path}")
    return summaries


def build_summary_table(summaries: dict) -> pd.DataFrame:
    """Tabel ringkasan 1 baris per model: mIoU, F1, FPS, params, dll."""
    rows = []
    for model_name, s in summaries.items():
        rows.append({
            "model"               : model_name,
            "test_miou"           : s.get("test_miou"),
            "test_f1"             : s.get("test_f1"),
            "test_precision"      : s.get("test_precision"),
            "test_recall"         : s.get("test_recall"),
            "test_false_alarm"    : s.get("test_false_alarm"),
            "val_best_miou"       : s.get("val_best_miou"),
            "fps"                 : s.get("fps"),
            "params_m"            : s.get("params_m"),
            "best_epoch"          : s.get("best_epoch"),
            "total_epochs_run"    : s.get("total_epochs_run"),
            "total_train_time_s"  : s.get("total_train_time_s"),
            "robust_blur"         : s.get("robustness", {}).get("blur"),
            "robust_noise"        : s.get("robustness", {}).get("noise"),
            "robust_brightness"   : s.get("robustness", {}).get("brightness"),
        })
    df = pd.DataFrame(rows).sort_values("test_miou", ascending=False).reset_index(drop=True)
    return df


def build_per_class_table(summaries: dict) -> pd.DataFrame:
    """Pivot per-class IoU: baris = kelas, kolom = model."""
    per_class = {}
    for model_name, s in summaries.items():
        pc = s.get("test_per_class_iou")
        if pc:
            per_class[model_name] = pc
    if not per_class:
        return pd.DataFrame()

    df = pd.DataFrame(per_class)
    mean_row = pd.DataFrame(df.mean(axis=0)).T
    mean_row.index = ["MEAN"]
    df = pd.concat([df.sort_index(), mean_row])
    return df


def plot_comparison(df_summary: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    means  = df_summary.set_index("model")["test_miou"].sort_values(ascending=False)
    colors = [COLOR_MAP.get(m, "#94a3b8") for m in means.index]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(means.index, means.values, color=colors, edgecolor="white")
    ax.axhline(y=0.42, color="red", ls="--", lw=1.5, label="Paper dacl10k (0.42, split test berbeda)")
    ax.set_ylabel("Mean IoU", fontsize=11)
    ax.set_title("Benchmark mIoU — dacl10k", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(means.values) * 1.15 if len(means) else 1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 60)
    print("  TAHAP 4 — Merge Results (jalankan manual, sekali, master)")
    print("=" * 60)

    print("\n[1/3] Membaca final_summary.json per model...")
    summaries = load_summaries()

    if not summaries:
        print("\nBelum ada model yang selesai evaluasi. Berhenti.")
        return

    if len(summaries) < len(EXPECTED_MODELS):
        missing = set(EXPECTED_MODELS) - set(summaries)
        print(f"\n  [WARNING] Model belum lengkap, masih kurang: {sorted(missing)}")
        print("  Merge tetap dilanjutkan dengan model yang tersedia.")

    print("\n[2/3] Membangun tabel ringkasan...")
    df_summary = build_summary_table(summaries)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "benchmark_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"  Tersimpan: {summary_path}")
    print("\n" + df_summary.to_string(index=False))

    per_class_path = RESULTS_DIR / "benchmark_per_class_iou.csv"
    df_per_class = build_per_class_table(summaries)
    if not df_per_class.empty:
        df_per_class.to_csv(per_class_path)
        print(f"\n  Tersimpan: {per_class_path}")

    print("\n[3/3] Membuat figure perbandingan...")
    fig_path = FIGURES_DIR / "benchmark_miou_comparison.png"
    plot_comparison(df_summary, fig_path)
    print(f"  Tersimpan: {fig_path}")

    print("\nMerge selesai.")


if __name__ == "__main__":
    main()
