"""Kiểm tra tái lập kết quả. Chỉ cần numpy, pandas, scikit-learn; không cần GPU hay bộ ảnh.

  python src/so_sanh_tai_lap.py                              Kiểm tra checksum, phân tập và tính lại độ đo từ results/
  python src/so_sanh_tai_lap.py --moi src/amd_odir5k_outputs  So thêm với một lần huấn luyện lại
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
METRICS = ["Accuracy", "Precision_AMD", "Sensitivity", "Specificity", "F1_AMD", "Macro_F1", "ROC_AUC", "PR_AUC", "Brier"]
errors = []


def check(ok, text):
    print(("[OK]  " if ok else "[SAI] ") + text)
    if not ok:
        errors.append(text)


def metrics(y, p, thr=0.5):
    h = (p >= thr).astype(int)
    return dict(zip(METRICS, [accuracy_score(y, h), precision_score(y, h, zero_division=0), recall_score(y, h),
                              recall_score(y, h, pos_label=0), f1_score(y, h), f1_score(y, h, average="macro"),
                              roc_auc_score(y, p), average_precision_score(y, p), brier_score_loss(y, p)]))


def check_saved_results():
    for line in (RES / "SHA256SUMS").read_text().split("\n"):
        if line.strip():
            want, name = line.split()
            check(hashlib.sha256((RES / name).read_bytes()).hexdigest() == want, f"checksum {name}")

    split = pd.read_csv(RES / "split_assignments.csv")
    patients = {k: set(g["patient_id"]) for k, g in split.groupby("split")}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        check(patients[a].isdisjoint(patients[b]), f"không bệnh nhân nào nằm ở cả {a} và {b}")
    check(split["raw_index"].is_unique, f"{len(split)} ảnh, không ảnh nào lặp lại trong danh sách phân tập")

    prob = pd.read_csv(RES / "test_probabilities.csv")
    test = split[split["split"] == "test"].set_index("raw_index")["class_name"].eq("AMD").astype(int)
    check(set(test.index) == set(prob["raw_index"]) and (test.loc[prob["raw_index"]].to_numpy() == prob["target"]).all(),
          "file xác suất khớp danh sách và nhãn của tập test")

    gap = 0.0
    for _, r in pd.read_csv(RES / "test_metrics_all_seeds.csv").iterrows():
        m = metrics(prob["target"], prob[f"{r['config']}_seed{r['seed']}"])
        gap = max(gap, max(abs(m[k] - r[k]) for k in METRICS))
    check(gap < 1e-6, f"tính lại độ đo của 12 mô hình từ xác suất: lệch lớn nhất {gap:.1e}")


def compare_new_run(new):
    old_cfg, new_cfg = (json.loads((d / "run_config.json").read_text(encoding="utf-8")) for d in (RES, new))
    print("\nLần chạy đã nộp:", old_cfg["started_at_utc"], old_cfg["device"], "| Lần chạy lại:", new_cfg["started_at_utc"], new_cfg["device"])
    for k in old_cfg["versions"]:
        if old_cfg["versions"][k] != new_cfg["versions"].get(k):
            print(f"  khác phiên bản {k}: {old_cfg['versions'][k]} -> {new_cfg['versions'].get(k)}")
    a, b = (pd.read_csv(d / "split_assignments.csv") for d in (RES, new))
    check(a.equals(b), "danh sách phân tập giống hệt lần chạy đã nộp")
    pa, pb = (pd.read_csv(d / "test_probabilities.csv") for d in (RES, new))
    rows = []
    for c in pa.columns[3:]:
        ma, mb = metrics(pa["target"], pa[c]), metrics(pb["target"], pb[c])
        rows += [{"mo_hinh": c, "do_do": k, "da_nop": ma[k], "chay_lai": mb[k], "chenh_lech": mb[k] - ma[k]} for k in METRICS]
    table = pd.DataFrame(rows)
    table.to_csv(new / "so_sanh_tai_lap.csv", index=False)
    print(table[table["mo_hinh"].str.endswith("seed42")].round(4).to_string(index=False))
    print("Chênh lệch tuyệt đối lớn nhất:", table["chenh_lech"].abs().max(), "| Đã lưu", new / "so_sanh_tai_lap.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moi", type=Path, help="thư mục kết quả của lần chạy lại")
    args = ap.parse_args()
    check_saved_results()
    if args.moi:
        compare_new_run(args.moi)
    print("\nKẾT LUẬN:", "ĐẠT" if not errors else f"{len(errors)} mục sai")
    sys.exit(bool(errors))
