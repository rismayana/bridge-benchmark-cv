"""
merge_results.py
=================
TAHAP 4 — Gabungkan hasil benchmark lintas model (dan lintas seed).

**Dijalankan MANUAL oleh satu orang** setelah model selesai training +
evaluasi. Tidak ada notebook training yang memanggil skrip ini, supaya tidak
ada 2 proses yang menulis file gabungan bersamaan. Tidak butuh GPU.

Input : outputs/<run>/final_summary.json
        run = <model> (seed 42) atau <model>_s<seed> (seed lain)
        outputs/results/fps_same_gpu.csv (opsional, dari eval/measure_fps.py)
Output: outputs/results/benchmark_runs.csv        1 baris per run
        outputs/results/benchmark_summary.csv     1 baris per model, rata-rata antar seed
                                                  (+ simpangan baku bila > 1 seed)
        outputs/results/benchmark_per_class_iou.csv
        outputs/figures/benchmark_miou_comparison.png

Usage:
    python eval/merge_results.py                    # semua seed yang ada
    python eval/merge_results.py --seeds 42         # hanya seed 42
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

OUTPUTS_DIR   = Path("outputs")
RESULTS_DIR   = OUTPUTS_DIR / "results"
FIGURES_DIR   = OUTPUTS_DIR / "figures"

# 4 model benchmark. unet_resnet dan yolov8 ditunda; tambahkan lagi bila dipakai.
EXPECTED_MODELS = ["segformer", "deeplabv3", "unet_effnet", "yolov11"]

COLOR_MAP = {
    "segformer"   : "#8b5cf6",
    "deeplabv3"   : "#10b981",
    "unet_effnet" : "#34d399",
    "unet_resnet" : "#6ee7b7",
    "yolov8"      : "#3b82f6",
    "yolov11"     : "#60a5fa",
}

# Kolom yang dirata-rata antar seed; yang bertanda * juga diberi simpangan baku.
METRICS = ["test_miou*", "test_f1*", "test_precision", "test_recall", "test_false_alarm*",
           "val_best_miou", "robust_blur*", "robust_noise*", "robust_brightness*",
           "best_epoch", "total_epochs_run", "total_train_time_s"]


def _seed_of(run: str) -> int:
    m = re.fullmatch(r"(.+)_s(\d+)", run)
    return int(m.group(2)) if m else 42


def load_summaries(seeds=None) -> dict:
    """{run: summary} untuk semua run model di EXPECTED_MODELS yang sudah selesai."""
    summaries = {}
    for model_name in EXPECTED_MODELS:
        runs = [model_name] + sorted(p.name for p in OUTPUTS_DIR.glob(f"{model_name}_s*")
                                     if re.fullmatch(rf"{model_name}_s\d+", p.name))
        found = []
        for run in runs:
            if seeds and _seed_of(run) not in seeds:
                continue
            path = OUTPUTS_DIR / run / "final_summary.json"
            if not path.exists():
                continue
            with open(path, "r", encoding="utf-8") as f:
                s = json.load(f)
            s["_model"], s["_seed"] = model_name, _seed_of(run)
            summaries[run] = s
            found.append(str(_seed_of(run)))
        print(f"  [{'OK' if found else 'SKIP'}] {model_name}: seed {', '.join(found) or '-'}")
    return summaries


def build_run_table(summaries: dict) -> pd.DataFrame:
    """1 baris per run."""
    rows = []
    for run, s in summaries.items():
        rows.append({
            "model"               : s["_model"],
            "seed"                : s["_seed"],
            "run"                 : run,
            "gpu_training"        : s.get("gpu"),
            "test_miou"           : s.get("test_miou"),
            "test_f1"             : s.get("test_f1"),
            "test_precision"      : s.get("test_precision"),
            "test_recall"         : s.get("test_recall"),
            "test_false_alarm"    : s.get("test_false_alarm"),
            "val_best_miou"       : s.get("val_best_miou"),
            "fps_gpu_training"    : s.get("fps"),
            "params_m"            : s.get("params_m"),
            "best_epoch"          : s.get("best_epoch"),
            "total_epochs_run"    : s.get("total_epochs_run"),
            "total_train_time_s"  : s.get("total_train_time_s"),
            "robust_blur"         : s.get("robustness", {}).get("blur"),
            "robust_noise"        : s.get("robustness", {}).get("noise"),
            "robust_brightness"   : s.get("robustness", {}).get("brightness"),
        })
    return pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)


def build_summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    """1 baris per model: rata-rata antar seed, simpangan baku untuk metrik utama."""
    rows = []
    for model_name, g in runs.groupby("model", sort=False):
        row = {"model": model_name, "n_seeds": len(g),
               "seeds": " ".join(map(str, sorted(g.seed))),
               "params_m": g.params_m.iloc[0]}
        for col in METRICS:
            name = col.rstrip("*")
            vals = pd.to_numeric(g[name], errors="coerce")
            row[name] = vals.mean()
            if col.endswith("*"):
                row[f"{name}_sd"] = vals.std(ddof=1) if len(g) > 1 else float("nan")
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("test_miou", ascending=False).reset_index(drop=True)

    # FPS di final_summary.json diukur di GPU sesi training masing-masing (tidak
    # setara). Kalau eval/measure_fps.py sudah dijalankan, pakai hasil satu GPU itu.
    fps_path = RESULTS_DIR / "fps_same_gpu.csv"
    if fps_path.exists():
        fps = pd.read_csv(fps_path)[["model", "fps", "latency_ms", "gpu"]]
        df = df.merge(fps, on="model", how="left")
        print(f"  FPS dari {fps_path} (GPU: {', '.join(fps['gpu'].unique())})")
    else:
        print("  [PERHATIAN] fps_same_gpu.csv belum ada; FPS antar model tidak setara.")
    if df.n_seeds.nunique() > 1:
        print("  [PERHATIAN] jumlah seed tidak sama antar model: "
              + ", ".join(f"{m}={n}" for m, n in zip(df.model, df.n_seeds)))
    return df


def build_per_class_table(summaries: dict) -> pd.DataFrame:
    """Pivot per-class IoU: baris = kelas, kolom = model (rata-rata antar seed)."""
    per_run = {run: s["test_per_class_iou"] for run, s in summaries.items()
               if s.get("test_per_class_iou")}
    if not per_run:
        return pd.DataFrame()
    df = pd.DataFrame(per_run)
    df = df.T.groupby([summaries[r]["_model"] for r in df.columns], sort=False).mean().T
    mean_row = pd.DataFrame(df.mean(axis=0)).T
    mean_row.index = ["MEAN"]
    return pd.concat([df.sort_index(), mean_row])


def plot_comparison(df_summary: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d      = df_summary.set_index("model").sort_values("test_miou", ascending=False)
    means  = d["test_miou"]
    err    = d["test_miou_sd"].fillna(0) if d["n_seeds"].max() > 1 else None
    colors = [COLOR_MAP.get(m, "#94a3b8") for m in means.index]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(means.index, means.values, yerr=err, capsize=6 if err is not None else 0,
                  color=colors, edgecolor="white")
    ax.axhline(y=0.42, color="red", ls="--", lw=1.5, label="Paper dacl10k (0.42, split test berbeda)")
    seeds = d["n_seeds"]
    ylabel = "Mean IoU" if seeds.max() == 1 else f"Mean IoU (rata-rata {seeds.max()} seed ± SD)"
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title("Benchmark mIoU — dacl10k", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(means.values) * 1.15 if len(means) else 1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                 f"{val:.3f}", ha="center", va="center", fontsize=10, fontweight="bold",
                 color="white")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="seed yang digabung (bawaan: semua yang ada)")
    args = ap.parse_args()

    print("=" * 60)
    print("  TAHAP 4 — Merge Results (jalankan manual, satu orang)")
    print("=" * 60)

    print("\n[1/3] Membaca final_summary.json per run...")
    summaries = load_summaries(args.seeds)
    if not summaries:
        print("\nBelum ada model yang selesai evaluasi. Berhenti.")
        return

    print("\n[2/3] Membangun tabel ringkasan...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_runs = build_run_table(summaries)
    df_runs.to_csv(RESULTS_DIR / "benchmark_runs.csv", index=False)
    print(f"  Tersimpan: {RESULTS_DIR / 'benchmark_runs.csv'}")

    df_summary = build_summary_table(df_runs)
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
