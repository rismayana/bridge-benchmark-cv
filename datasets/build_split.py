"""
build_split.py
===============
TAHAP 2 — Resplit dataset dacl10k 80:10:10, stratified multi-label.

**Dijalankan SEKALI oleh akun master saja.** Notebook kolaborator hanya
LOAD manifest yang sudah dihasilkan script ini (read-only) — jangan
dijalankan ulang oleh masing-masing dari 4 notebook training.

Apa yang dilakukan:
  1. Gabungkan data/dacl10k/train/ + data/dacl10k/val/ jadi satu pool
     (data/dacl10k/test/ TIDAK diikutkan — itu official test set DACL10k
     tanpa label, dibiarkan terpisah apa adanya).
  2. Baca semua JSON annotation, bangun label indicator multi-label
     (gambar x 19 kelas) dari field "classTitle" tiap object.
  3. Split 80:10:10 pakai iterative stratification multi-label
     (iterstrat), seed tetap (random_state=42) — deterministic &
     reproducible.
  4. TIDAK memindah/menyalin file gambar/JSON secara fisik (menghindari
     sync storm Google Drive Desktop ke 3 akun kolaborator lain).
     Hasil split cukup berupa manifest CSV berisi image_id + kolom
     source_split (train/val lama) supaya loader tahu di folder fisik
     mana file itu berada.
  5. Simpan data/dacl10k/split_report.csv — distribusi kelas per split,
     untuk diaudit / dipakai di metodologi paper.

Output:
  data/dacl10k/manifest_train.csv
  data/dacl10k/manifest_val.csv
  data/dacl10k/manifest_test.csv
  data/dacl10k/split_report.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datasets.dacl10k_loader import ALL_CLASSES, CLASS_TO_IDX, NUM_CLASSES

RANDOM_STATE = 42
DATA_ROOT    = Path("data/dacl10k")
OLD_SPLITS   = ["train", "val"]   # pool digabung dari sini; "test" TIDAK diikutkan

TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.8, 0.1, 0.1


# ─────────────────────────────────────────────
#  1. SCAN POOL (train/ + val/ lama) & BANGUN LABEL MATRIX
# ─────────────────────────────────────────────

def scan_pool() -> pd.DataFrame:
    """Scan data/dacl10k/{train,val}/ann/*.json, kembalikan DataFrame
    dengan kolom: image_id, source_split, img_ext, lalu 1 kolom per kelas
    (1 = kelas itu muncul di gambar, 0 = tidak)."""
    rows = []
    for split in OLD_SPLITS:
        ann_dir = DATA_ROOT / split / "ann"
        img_dir = DATA_ROOT / split / "img"
        ann_files = sorted(ann_dir.glob("*.json"))
        print(f"  Scanning {split}/ann/ ... {len(ann_files)} file JSON")

        for ann_path in ann_files:
            # nama file gambar = nama ann tanpa ".json"
            img_name = ann_path.name[:-5]  # strip ".json"
            img_path = img_dir / img_name
            if not img_path.exists():
                continue

            with open(ann_path, "r", encoding="utf-8") as f:
                ann_data = json.load(f)

            present = np.zeros(NUM_CLASSES, dtype=np.uint8)
            for obj in ann_data.get("objects", []):
                cls_title = obj.get("classTitle", "")
                if cls_title in CLASS_TO_IDX:
                    present[CLASS_TO_IDX[cls_title]] = 1

            row = {
                "image_id"     : img_name,
                "source_split" : split,
            }
            for cls_name, val in zip(ALL_CLASSES, present):
                row[cls_name] = int(val)
            rows.append(row)

    df = pd.DataFrame(rows)
    return df


# ─────────────────────────────────────────────
#  2. STRATIFIED MULTI-LABEL SPLIT (iterstrat)
# ─────────────────────────────────────────────

def stratified_split(df: pd.DataFrame):
    """Split df jadi train/val/test 80:10:10 pakai iterative
    stratification multi-label. Return 3 DataFrame (train, val, test)."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    X = df["image_id"].values.reshape(-1, 1)
    Y = df[ALL_CLASSES].values

    # Split 1: pisahkan train (80%) vs temp (20% = val+test)
    msss1 = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE,
    )
    train_idx, temp_idx = next(msss1.split(X, Y))

    # Split 2: dari temp (20%), pisahkan val (10%) vs test (10%) -> 50:50 dari temp
    X_temp = X[temp_idx]
    Y_temp = Y[temp_idx]
    msss2 = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.5,
        random_state=RANDOM_STATE,
    )
    val_idx_rel, test_idx_rel = next(msss2.split(X_temp, Y_temp))

    val_idx  = temp_idx[val_idx_rel]
    test_idx = temp_idx[test_idx_rel]

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val   = df.iloc[val_idx].reset_index(drop=True)
    df_test  = df.iloc[test_idx].reset_index(drop=True)

    return df_train, df_val, df_test


# ─────────────────────────────────────────────
#  3. SPLIT REPORT
# ─────────────────────────────────────────────

def build_split_report(df_train, df_val, df_test) -> pd.DataFrame:
    """Hitung jumlah + proporsi gambar yang mengandung tiap kelas, per split."""
    splits = {"train": df_train, "val": df_val, "test": df_test}
    totals = {name: len(d) for name, d in splits.items()}
    grand_total = sum(totals.values())

    records = []
    for cls in ALL_CLASSES:
        rec = {"class": cls}
        total_occurrence = 0
        for name, d in splits.items():
            cnt = int(d[cls].sum())
            total_occurrence += cnt
            rec[f"{name}_count"] = cnt
            rec[f"{name}_pct_of_split"] = round(100 * cnt / totals[name], 2) if totals[name] else 0.0
        for name in splits:
            rec[f"{name}_share_of_class"] = (
                round(100 * rec[f"{name}_count"] / total_occurrence, 2)
                if total_occurrence else 0.0
            )
        rec["total_occurrence"] = total_occurrence
        records.append(rec)

    report = pd.DataFrame(records)

    # Baris ringkasan jumlah gambar per split
    summary_row = {"class": "__TOTAL_IMAGES__"}
    for name in splits:
        summary_row[f"{name}_count"] = totals[name]
        summary_row[f"{name}_pct_of_split"] = round(100 * totals[name] / grand_total, 2)
        summary_row[f"{name}_share_of_class"] = float("nan")
    summary_row["total_occurrence"] = grand_total
    report = pd.concat([report, pd.DataFrame([summary_row])], ignore_index=True)

    return report


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  TAHAP 2 — Resplit dacl10k 80:10:10 (stratified multi-label)")
    print(f"  random_state = {RANDOM_STATE}")
    print("=" * 60)

    print("\n[1/4] Scan pool (train/ + val/ lama)...")
    df = scan_pool()
    print(f"  Total pool: {len(df)} gambar")
    assert len(df) > 0, "Pool kosong — cek struktur folder data/dacl10k/"

    print("\n[2/4] Stratified multi-label split (iterstrat)...")
    df_train, df_val, df_test = stratified_split(df)
    print(f"  train : {len(df_train):5d} ({100*len(df_train)/len(df):.1f}%)")
    print(f"  val   : {len(df_val):5d} ({100*len(df_val)/len(df):.1f}%)")
    print(f"  test  : {len(df_test):5d} ({100*len(df_test)/len(df):.1f}%)")

    # Sanity check: tidak ada overlap image_id antar split
    ids_train = set(df_train["image_id"])
    ids_val   = set(df_val["image_id"])
    ids_test  = set(df_test["image_id"])
    assert not (ids_train & ids_val), "Overlap train/val!"
    assert not (ids_train & ids_test), "Overlap train/test!"
    assert not (ids_val & ids_test), "Overlap val/test!"
    print("  Sanity check OK: tidak ada overlap image_id antar split")

    print("\n[3/4] Simpan manifest...")
    manifest_cols = ["image_id", "source_split"] + ALL_CLASSES
    df_train[manifest_cols].to_csv(DATA_ROOT / "manifest_train.csv", index=False)
    df_val[manifest_cols].to_csv(DATA_ROOT / "manifest_val.csv", index=False)
    df_test[manifest_cols].to_csv(DATA_ROOT / "manifest_test.csv", index=False)
    print(f"  {DATA_ROOT / 'manifest_train.csv'}")
    print(f"  {DATA_ROOT / 'manifest_val.csv'}")
    print(f"  {DATA_ROOT / 'manifest_test.csv'}")

    print("\n[4/4] Bangun split_report.csv...")
    report = build_split_report(df_train, df_val, df_test)
    report_path = DATA_ROOT / "split_report.csv"
    report.to_csv(report_path, index=False)
    print(f"  {report_path}")

    # Flag kelas yang representasinya di val/test jauh di bawah target 10%
    print("\n  Cek representasi kelas minoritas (target ~10% tiap split):")
    minority_watch = [
        "washouts/concrete corrosion", "cavity", "hollowareas",
        "rockpocket", "joint tape", "wetspot",
    ]
    for cls in minority_watch:
        row = report[report["class"] == cls].iloc[0]
        print(f"    {cls:<32} train={int(row['train_count']):4d}  "
              f"val={int(row['val_count']):3d}  test={int(row['test_count']):3d}")
        if row["val_count"] == 0 or row["test_count"] == 0:
            print(f"      [WARNING] Kelas '{cls}' HILANG dari val atau test!")

    print("\nSplit selesai. File fisik gambar/JSON TIDAK dipindah/disalin.")
    print("   Loader membaca manifest ini + folder train/val lama secara langsung.")


if __name__ == "__main__":
    main()
