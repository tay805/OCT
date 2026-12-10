import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from octbench.common import file_sha256, load_config, obj_sha256, read_json, write_json
from octbench.data import cached_hashes, cached_ssim, index_kermany, index_octdl, near_duplicate_pairs


def counts_table(df, by):
    t = df.groupby([by, "label"]).agg(images=("image_id", "size"), patients=("patient_id", "nunique")).reset_index()
    return t.to_dict(orient="records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--kermany_root", required=True)
    ap.add_argument("--octdl_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / "prepare_done.json"
    split_cfg_sha = obj_sha256({x: cfg[x] for x in ["seed_split", "classes", "split", "xai_subset"]})
    if done_path.exists():
        old_sha = read_json(done_path).get("split_config_sha256")
        if old_sha == split_cfg_sha:
            print("skip", out)
            return
        archive = out / "archive" / str(old_sha)[:12]
        archive.mkdir(parents=True, exist_ok=True)
        for name in ["split.csv", "octdl_index.csv", "removed.csv", "near_duplicate_pairs.csv", "leakage_report.json",
                     "counts.json", "xai_subset.csv", "octdl_unmatched.csv", "prepare_done.json",
                     "neardup_summary.json", "neardup_pairs.png", "neardup_sample.csv"]:
            if (out / name).exists():
                shutil.copy2(out / name, archive / name)
        done_path.unlink()
        print("archived previous split to", archive)
    report = {}
    removed = []

    k, skipped = index_kermany(a.kermany_root)
    report["kermany_files_indexed"] = int(len(k))
    report["kermany_files_skipped_name_pattern"] = len(skipped)
    report["kermany_skipped_examples"] = skipped[:20]
    report["kermany_label_folder_mismatch"] = int((k["label"] != k["folder_label"]).sum())
    report["kermany_official_split_raw"] = k["official_split"].value_counts().to_dict()

    md5, ph, h, w = cached_hashes(k["path"].tolist(), out / "hash_cache" / "kermany", a.workers)
    k["md5"] = md5
    k["phash"] = ph
    k["height"] = h
    k["width"] = w

    dup_same_file = k.duplicated(["image_id", "md5"], keep="first")
    for _, r in k[dup_same_file].iterrows():
        removed.append({"image_id": r["image_id"], "path": r["path"], "reason": "same file indexed twice"})
    k = k[~dup_same_file].reset_index(drop=True)
    dup_name = k.duplicated("image_id", keep=False)
    report["kermany_same_name_different_pixels"] = int(dup_name.sum())
    if dup_name.any():
        k.loc[dup_name, "image_id"] = k.loc[dup_name].apply(lambda r: r["official_split"] + "/" + r["image_id"], axis=1)

    k["pool"] = np.where(k["official_split"] == "test", "test", "pool")
    report["kermany_official_val_merged_into_pool"] = int((k["official_split"] == "val").sum())
    report["kermany_unknown_folder_merged_into_pool"] = int((k["official_split"] == "unknown").sum())

    hashes = k["phash"].values.astype(np.uint64)
    pairs, within = near_duplicate_pairs(hashes, k["patient_id"].values, hashes, k["patient_id"].values,
                                         cfg["split"]["phash_max_hamming"], same=True)
    report["near_duplicate_candidates_same_patient"] = within
    report["near_duplicate_candidates_cross_patient"] = int(len(pairs))
    ii, jj, dd = pairs[:, 0], pairs[:, 1], pairs[:, 2]
    paths = k["path"].values
    ssim = cached_ssim(list(zip(paths[ii], paths[jj])), out / "ssim_cache" / "kermany",
                       cfg["split"]["ssim_size"], a.workers)
    confirmed = ssim >= cfg["split"]["ssim_min"]
    report["near_duplicate_pairs_cross_patient_confirmed"] = int(confirmed.sum())

    pid = k["patient_id"].values
    parent = {p: p for p in np.unique(pid)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    md5_links = 0
    for _, g in k.groupby("md5")["patient_id"]:
        u = g.unique()
        for q in u[1:]:
            union(u[0], q)
            md5_links += 1
    report["patient_links_from_identical_pixels"] = md5_links
    for i, j in zip(ii[confirmed], jj[confirmed]):
        union(pid[i], pid[j])
    k["group_id"] = [find(p) for p in pid]
    gsize = k.groupby("group_id")["patient_id"].nunique()
    report["patients"] = int(len(parent))
    report["split_groups"] = int(len(gsize))
    report["groups_with_several_patients"] = int((gsize > 1).sum())
    report["patients_in_multi_patient_groups"] = int(gsize[gsize > 1].sum())
    report["images_in_multi_patient_groups"] = int(k["group_id"].isin(gsize[gsize > 1].index).sum())
    report["largest_group_patients"] = int(gsize.max())
    report["largest_group_images"] = int(k["group_id"].value_counts().max())
    report["group_size_patients_histogram"] = {int(x): int(n) for x, n in gsize.value_counts().sort_index().items()}

    test_patients = set(k.loc[k["pool"] == "test", "patient_id"])
    test_groups = set(k.loc[k["pool"] == "test", "group_id"])
    overlap = k[(k["pool"] == "pool") & k["group_id"].isin(test_groups)]
    direct = overlap["patient_id"].isin(test_patients)
    report["official_test_patients_also_in_train_folder"] = int(overlap.loc[direct, "patient_id"].nunique())
    report["official_test_overlap_images_removed_from_pool"] = int(direct.sum())
    report["official_test_linked_patients_removed_from_pool"] = int(overlap.loc[~direct, "patient_id"].nunique())
    report["official_test_linked_images_removed_from_pool"] = int((~direct).sum())
    for (_, r), dr in zip(overlap.iterrows(), direct.values):
        removed.append({"image_id": r["image_id"], "path": r["path"],
                        "reason": "patient also in official test" if dr else "patient linked to official test by a duplicate image"})
    keep = ~k.index.isin(overlap.index)
    old_to_new = np.full(len(k), -1)
    old_to_new[keep] = np.arange(int(keep.sum()))
    k = k[keep].reset_index(drop=True)

    pool = k[k["pool"] == "pool"].copy()
    counts = pool.groupby(["group_id", "label"]).size().reset_index(name="n")
    counts = counts.sort_values(["group_id", "n", "label"], ascending=[True, False, True])
    maj = counts.drop_duplicates("group_id").set_index("group_id")["label"]
    y = pool["group_id"].map(maj).values
    sgkf = StratifiedGroupKFold(n_splits=cfg["split"]["n_folds"], shuffle=True, random_state=cfg["seed_split"])
    fold = np.full(len(pool), -1)
    for f, (_, idx) in enumerate(sgkf.split(np.zeros(len(pool)), y, pool["group_id"].values)):
        fold[idx] = f
    fold_to_subset = {f: s for s, fs in cfg["split"]["folds"].items() for f in fs}
    k["fold"] = -1
    k.loc[pool.index, "fold"] = fold
    k["subset"] = "test"
    k.loc[pool.index, "subset"] = [fold_to_subset[f] for f in fold]

    multi = k.groupby("patient_id")["label"].nunique()
    report["patients_with_several_labels"] = int((multi > 1).sum())
    md5_groups = k.groupby("md5")["image_id"].transform("size")
    report["exact_duplicate_images_total"] = int((md5_groups > 1).sum())

    sub = k["subset"].values
    ids = k["image_id"].values
    ni, nj = old_to_new[ii], old_to_new[jj]
    sub_a = np.where(ni >= 0, sub[np.maximum(ni, 0)], "removed")
    sub_b = np.where(nj >= 0, sub[np.maximum(nj, 0)], "removed")
    all_ids = np.empty(len(old_to_new), dtype=object)
    all_ids[old_to_new >= 0] = ids
    all_ids[old_to_new < 0] = overlap["image_id"].values
    both = (sub_a != "removed") & (sub_b != "removed")
    cross = both & (sub_a != sub_b)
    pd.DataFrame({"image_a": all_ids[ii], "patient_a": pid[ii], "subset_a": sub_a,
                  "image_b": all_ids[jj], "patient_b": pid[jj], "subset_b": sub_b,
                  "hamming": dd, "ssim": ssim, "confirmed": confirmed,
                  "removed": ""}).to_csv(out / "near_duplicate_pairs.csv", index=False)
    report["near_duplicate_candidates_cross_subset"] = int(cross.sum())
    report["near_duplicate_pairs_cross_subset_confirmed"] = int((cross & confirmed).sum())
    report["near_duplicate_images_removed"] = 0
    if report["near_duplicate_pairs_cross_subset_confirmed"] != 0:
        raise RuntimeError("confirmed duplicate crosses subsets after group split")
    if int((k.groupby("group_id")["subset"].nunique() > 1).sum()) != 0:
        raise RuntimeError("group overlap remains after splitting")
    pat_subsets = k.groupby("patient_id")["subset"].nunique()
    report["patients_in_more_than_one_subset_final"] = int((pat_subsets > 1).sum())
    if report["patients_in_more_than_one_subset_final"] != 0:
        raise RuntimeError("patient overlap remains after splitting")

    o, unmatched = index_octdl(a.octdl_root)
    report["octdl_rows_matched"] = int(len(o))
    report["octdl_rows_unmatched"] = int(len(unmatched))
    unmatched.to_csv(out / "octdl_unmatched.csv", index=False)
    omd5, oph, oh, ow = cached_hashes(o["path"].tolist(), out / "hash_cache" / "octdl", a.workers)
    o["md5"] = omd5
    o["height"] = oh
    o["width"] = ow
    xpairs, _ = near_duplicate_pairs(oph.astype(np.uint64), np.zeros(len(o)), k["phash"].values.astype(np.uint64),
                                     np.ones(len(k)), cfg["split"]["phash_max_hamming"])
    o["near_dup_of_kermany"] = False
    if len(xpairs):
        xs = cached_ssim(list(zip(o["path"].values[xpairs[:, 0]], k["path"].values[xpairs[:, 1]])),
                         out / "ssim_cache" / "octdl", cfg["split"]["ssim_size"], a.workers)
        hit = xpairs[xs >= cfg["split"]["ssim_min"], 0]
        o.loc[np.unique(hit), "near_dup_of_kermany"] = True
    report["octdl_kermany_hash_candidates"] = int(len(np.unique(xpairs[:, 0]))) if len(xpairs) else 0
    report["octdl_images_confirmed_near_duplicate_of_kermany"] = int(o["near_dup_of_kermany"].sum())
    report["octdl_exact_duplicate_of_kermany"] = int(o["md5"].isin(set(k["md5"])).sum())

    rng = np.random.default_rng(cfg["xai_subset"]["seed"])
    xai = []
    test = k[k["subset"] == "test"].sort_values("image_id")
    for c in cfg["classes"]:
        ids = test.loc[test["label"] == c, "image_id"].values
        n = min(cfg["xai_subset"]["per_class"], len(ids))
        xai.extend(rng.choice(ids, size=n, replace=False).tolist())
    pd.DataFrame({"image_id": xai}).to_csv(out / "xai_subset.csv", index=False)

    k["rel_path"] = [str(Path(p).relative_to(a.kermany_root)) for p in k["path"]]
    o["rel_path"] = [str(Path(p).relative_to(a.octdl_root)) for p in o["path"]]
    k[["image_id", "patient_id", "group_id", "label", "subset", "fold", "official_split", "rel_path", "md5", "height", "width"]].to_csv(
        out / "split.csv", index=False)
    o[["image_id", "patient_id", "eye", "label_octdl", "label", "in_label_space", "near_dup_of_kermany", "rel_path",
       "md5", "height", "width"]].to_csv(out / "octdl_index.csv", index=False)
    pd.DataFrame(removed, columns=["image_id", "path", "reason"]).to_csv(out / "removed.csv", index=False)
    report["removed_total"] = len(removed)
    report["removed_by_reason"] = pd.DataFrame(removed, columns=["image_id", "path", "reason"])["reason"].value_counts().to_dict()
    write_json(out / "leakage_report.json", report)
    write_json(out / "counts.json", {
        "kermany": counts_table(k, "subset"),
        "octdl": counts_table(o.assign(label=o["label_octdl"]), "in_label_space"),
        "split_csv_sha256": file_sha256(out / "split.csv"),
        "config_sha256": file_sha256(a.config),
    })
    write_json(done_path, {"split_config_sha256": split_cfg_sha, "split_csv_sha256": file_sha256(out / "split.csv")})
    print(pd.DataFrame(counts_table(k, "subset")).to_string(index=False))
    print(report)


if __name__ == "__main__":
    main()
