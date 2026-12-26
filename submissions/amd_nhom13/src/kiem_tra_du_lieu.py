"""Kiểm tra bộ dữ liệu gốc bumbledeep/odir: phiên bản, checksum, giá trị thiếu, tuổi, giới, EXIF, ảnh trùng.

Chạy: python src/kiem_tra_du_lieu.py   (từ thư mục amd_nhom13, cần mạng để tải khoảng 397 MB)
Kết quả chỉ gồm số đếm và mã số, không có ảnh: results/kiem_tra_du_lieu.json, results/anh_gan_trung.csv
"""
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

RES = Path(__file__).resolve().parent.parent / "results"
DATASET = "bumbledeep/odir"
KEEP = {"normal": "Normal", "age_related_macular_degeneration": "AMD"}
NEAR = 3      # số bit khác nhau tối đa của dHash 256 bit để coi là gần trùng


def dhash(im, size=16):
    a = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def source_info():
    """Phiên bản và checksum của đúng file đã tải."""
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().dataset_info(DATASET)
    files = [s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet")]
    out = {"revision": info.sha, "last_modified": str(info.last_modified),
           "license_tren_the_du_lieu": (info.card_data or {}).get("license"), "files": {}}
    for f in files:
        path = Path(hf_hub_download(DATASET, f, repo_type="dataset", revision=info.sha))
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        out["files"][f] = {"bytes": path.stat().st_size, "sha256": h.hexdigest()}
    return out


def describe(g):
    age = pd.to_numeric(g["age"], errors="coerce")
    return {"anh": len(g), "benh_nhan": int(g["patient_id"].nunique()), "tuoi_trung_binh": round(float(age.mean()), 1),
            "tuoi_sd": round(float(age.std()), 1), "tuoi_min": float(age.min()), "tuoi_max": float(age.max()),
            "gioi": g["sex"].astype(str).value_counts().to_dict()}


def main():
    from datasets import load_dataset
    out = {"thoi_diem_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "nguon": source_info()}
    raw = load_dataset(DATASET, split="train", revision=out["nguon"]["revision"])
    df = pd.DataFrame({c: raw[c] for c in ["patient_id", "age", "sex", "label", "label_code"]})
    df["raw_index"] = range(len(df))
    out["tong_dong"], out["tong_benh_nhan"] = len(df), int(df["patient_id"].nunique())
    out["so_anh_theo_nhan"] = df["label"].value_counts().to_dict()
    out["ty_le_thieu_phan_tram"] = (df.isna().mean() * 100).round(3).to_dict()
    out["label_code_theo_nhan"] = df.groupby("label")["label_code"].unique().map(lambda v: [str(x) for x in v]).to_dict()

    split = pd.read_csv(RES / "split_assignments.csv")
    kept = df[df["label"].isin(KEEP)].merge(split[["raw_index", "class_name", "split"]], on="raw_index", how="left")
    out["khop_phan_tap_da_nop"] = bool(len(kept) == len(split) and (kept["label"].map(KEEP) == kept["class_name"]).all())
    out["benh_nhan_khong_nhat_quan_tuoi_gioi"] = int((df.groupby("patient_id")[["age", "sex"]].nunique() > 1).any(axis=1).sum())
    out["tuoi_gioi_theo_lop"] = {k: describe(g) for k, g in kept.groupby("class_name")}
    out["tuoi_gioi_theo_tap"] = {k: describe(g) for k, g in kept.groupby("split")}
    age = pd.to_numeric(kept["age"], errors="coerce")
    test = (kept["split"] == "test") & age.notna()
    out["roc_auc_test_chi_dung_tuoi"] = round(float(roc_auc_score(kept.loc[test, "class_name"].eq("AMD"), age[test])), 4)

    sizes, modes, exif, exact, hashes = {}, {}, 0, [], []
    for i in kept["raw_index"]:
        im = raw[int(i)]["image"]
        sizes[str(im.size)] = sizes.get(str(im.size), 0) + 1
        modes[im.mode] = modes.get(im.mode, 0) + 1
        exif += bool(len(im.getexif()))
        exact.append(hashlib.md5(np.asarray(im.convert("RGB")).tobytes()).hexdigest())
        hashes.append(dhash(im))
    out["kich_thuoc_anh"], out["che_do_mau"], out["anh_co_exif"] = sizes, modes, exif

    kept["exact"] = exact
    H, popcount = np.stack(hashes), np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    pairs = []
    for a in range(len(H) - 1):
        d = popcount[H[a + 1:] ^ H[a]].sum(1)
        pairs += [(a, a + 1 + int(b), int(d[b])) for b in np.flatnonzero(d <= NEAR)]
    same = {tuple(p) for _, g in kept.groupby("exact") if len(g) > 1 for p in combinations(g.index, 2)}
    pairs += [(a, b, 0) for a, b in same - {(a, b) for a, b, _ in pairs}]
    rows = [{"raw_index_1": kept.at[a, "raw_index"], "raw_index_2": kept.at[b, "raw_index"], "bit_khac": d,
             "giong_het": (a, b) in same, "patient_1": kept.at[a, "patient_id"], "patient_2": kept.at[b, "patient_id"],
             "lop_1": kept.at[a, "class_name"], "lop_2": kept.at[b, "class_name"],
             "tap_1": kept.at[a, "split"], "tap_2": kept.at[b, "split"]} for a, b, d in sorted(pairs)]
    dup = pd.DataFrame(rows, columns=["raw_index_1", "raw_index_2", "bit_khac", "giong_het", "patient_1", "patient_2",
                                      "lop_1", "lop_2", "tap_1", "tap_2"])
    dup.to_csv(RES / "anh_gan_trung.csv", index=False)
    out["anh_trung"] = {"nguong_bit": NEAR, "cap_giong_het": int(dup["giong_het"].sum()), "cap_gan_trung": len(dup),
                        "cap_khac_benh_nhan": int((dup["patient_1"] != dup["patient_2"]).sum()),
                        "cap_nam_o_hai_tap": int((dup["tap_1"] != dup["tap_2"]).sum()),
                        "cap_khac_nhan": int((dup["lop_1"] != dup["lop_2"]).sum())}
    text = json.dumps(out, ensure_ascii=False, indent=2, default=str)
    (RES / "kiem_tra_du_lieu.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
