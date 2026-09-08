#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出 Fusion 的 original-only/TTA 结果及可审计运行元数据。

脚本复用已有 outer/inner checkpoint，不重新训练；original-only 阈值由
对应 outer fold 的 inner OOF 原始视图重新选择，TTA 固定使用该阈值。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

import train_fusion as model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
ABLATIONS = tuple(model.ABLATION_MODES)
VIEW_RE = re.compile(r"(?:_aug|_augmentation)[-_]?(\d+)$", re.I)
FOLD_MAP = {}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, check=False)
        return r.stdout.strip() or "not_available"
    except (OSError, subprocess.SubprocessError):
        return "not_available"


def samples_frame():
    rows = model.collect_samples(model.ROOT_DIR)
    if not rows:
        raise FileNotFoundError(f"没有找到 Fusion 样本：{model.ROOT_DIR}")
    frame = pd.DataFrame(rows)
    frame["video_key"] = frame["video_key"].astype(str)
    frame["filename"] = frame["filename"].astype(str)
    return frame


def split_map(ablation_dir):
    path = ablation_dir / "split_manifest.csv"
    split = pd.read_csv(path, encoding="utf-8-sig")
    split.columns = split.columns.astype(str).str.strip()
    required = {"video_key", "outer_fold", "role"}
    if required - set(split.columns):
        raise ValueError(f"{path} 缺少字段：{sorted(required - set(split.columns))}")
    split["video_key"] = split["video_key"].astype(str).str.strip()
    split["outer_fold"] = pd.to_numeric(split["outer_fold"]).astype(int)
    outer = split[split["role"].eq("outer_test")].drop_duplicates("video_key")
    folds = dict(zip(outer.video_key, outer.outer_fold))
    return split, folds


def view_metadata(sample, folds):
    key = str(sample["video_key"])
    stem = Path(sample["filename"]).stem
    m = VIEW_RE.search(stem)
    if m:
        view, kind, seed, original = f"aug_{int(m.group(1))}", "augmentation", int(m.group(1)), False
    else:
        view, kind, seed, original = "original", "original", "", stem == key
    return {
        "animal_id": key, "source_video_id": key,
        "filepath": os.path.abspath(str(sample["path"])),
        "label": int(sample["label"]), "fold": int(folds.get(key, -1)),
        "outer_fold": int(folds.get(key, -1)), "view_id": view,
        "is_original": bool(original), "augmentation_type": kind,
        "augmentation_seed": seed,
    }


def make_view_manifest(samples, folds):
    rows = [view_metadata(row, folds) for row in samples.to_dict("records")]
    result = pd.DataFrame(rows)
    result["bytes"] = result["filepath"].map(lambda x: Path(x).stat().st_size)
    result["sha256"] = result["filepath"].map(lambda x: sha256(Path(x)))
    return result.sort_values(["fold", "source_video_id", "view_id", "filepath"]).reset_index(drop=True)


def load_inner_models(ablation, outer_fold, inner_fold):
    directory = OUT / ablation / f"outer_fold_{outer_fold}" / f"inner_fold_{inner_fold}"
    paths = sorted(directory.glob("ep_*.pth"),
                   key=lambda p: int(re.search(r"ep_(\d+)", p.name).group(1)))
    if not paths:
        raise FileNotFoundError(f"内层 checkpoint 不存在：{directory}")
    networks = []
    for path in paths:
        net = model.EventFusionNet(ablation=ablation).to(model.DEVICE)
        net.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
        net.eval()
        networks.append(net)
    return networks


@torch.no_grad()
def predict_views(networks, rows, stat_mean, stat_std, seed, desc):
    if not rows:
        return []
    dataset = model.EventDataset(rows, is_train=False, stat_mean=stat_mean, stat_std=stat_std)
    loader = model.make_loader(dataset, model.BATCH_SIZE, seed=seed)
    output, offset = [], 0
    for frames, stats, labels, keys in tqdm(loader, desc=desc):
        n = int(labels.shape[0])
        batch = rows[offset:offset + n]
        frames, stats = frames.to(model.DEVICE), stats.to(model.DEVICE)
        logits = [net(frames, stats) for net in networks]
        probs = torch.softmax(torch.stack(logits).mean(0), dim=-1)[:, 1].cpu().numpy()
        gate = torch.stack([net.fusion.last_weights for net in networks]).mean(0).cpu().numpy()
        for idx, (prob, label, key, sample) in enumerate(zip(probs, labels.cpu().numpy(), keys, batch)):
            metadata = view_metadata(sample, FOLD_MAP)
            if metadata["source_video_id"] != str(key):
                raise AssertionError("DataLoader 顺序与样本元数据不一致")
            item = {**metadata, "probability": float(prob)}
            for gate_idx, gate_value in enumerate(gate[idx]):
                item[f"gate_weight_{gate_idx}"] = float(gate_value)
            output.append(item)
        offset += n
    return output


def aggregate(records, threshold):
    if not records:
        raise ValueError("没有可聚合的预测记录")
    frame = pd.DataFrame(records)
    rows = []
    for key, group in frame.groupby("source_video_id", sort=True):
        probs = group["probability"].to_numpy(float)
        if model.AGG_MODE == "topk_mean":
            probs = np.sort(probs)[-min(model.TOPK_NUM, len(probs)):]
        prob = float(np.mean(probs) if model.AGG_MODE == "topk_mean" else np.median(probs))
        rows.append({"animal_id": str(key), "video_key": str(key),
                     "label": int(group["label"].iloc[0]), "probability": prob,
                     "threshold": float(threshold),
                     "prediction": int(prob >= threshold), "n_views": len(group)})
    return pd.DataFrame(rows)


def original_threshold(ablation, outer, split, samples):
    parts = []
    subset = split[(split.outer_fold == outer) & split.role.eq("inner_val")]
    for inner in sorted(int(x) for x in subset.inner_fold.dropna().unique()):
        val_keys = set(subset.loc[subset.inner_fold.eq(inner), "video_key"])
        fit_keys = set(split.loc[(split.outer_fold == outer) &
                                 split.role.eq("inner_train") &
                                 split.inner_fold.eq(inner), "video_key"])
        val = samples[samples.video_key.isin(val_keys)].to_dict("records")
        fit = samples[samples.video_key.isin(fit_keys)].to_dict("records")
        mean, std = model.compute_stat_scaler(fit)
        records = predict_views(load_inner_models(ablation, outer, inner), val,
                                mean, std, model.RANDOM_SEED + outer * 100 + inner,
                                f"{ablation}/outer{outer}/inner{inner}")
        parts.append(aggregate([r for r in records if r["is_original"]], 0.5))
    oof = pd.concat(parts, ignore_index=True)
    if oof.video_key.duplicated().any():
        raise AssertionError("original-only inner OOF 出现重复视频")
    threshold, _ = model.search_best_threshold(oof.rename(columns={"probability": "agg_prob"}))
    return float(threshold), oof


def resolved_config(path, source):
    value = {"source_yaml": str(source.resolve()),
             "runtime_parameters": model.build_config_snapshot(),
             "audit": {"threshold_source": "original_only_inner_oof",
                       "tta_threshold_policy": "fixed_original_only_threshold",
                       "script": str(Path(__file__).resolve())}}
    path.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return sha256(path)


def runtime_report():
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version, "platform": platform.platform(),
            "hostname": platform.node(), "torch": torch.__version__,
            "device": str(model.DEVICE),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_device_count": int(torch.cuda.device_count())}


def checkpoint_hashes(directory, ablation, config_hash, split_hash, commit):
    rows = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix not in {".pt", ".pth", ".pkl"}:
            continue
        rel = path.relative_to(OUT).as_posix()
        m = re.search(r"outer_fold_(\d+)", rel)
        rows.append({"model": "fusion", "ablation": ablation,
                     "outer_fold": int(m.group(1)) if m else "",
                     "relative_path": rel, "bytes": path.stat().st_size,
                     "sha256": sha256(path), "code_commit": commit,
                     "config_sha256": config_hash,
                     "training_manifest_sha256": split_hash})
    result = pd.DataFrame(rows)
    result.to_csv(directory / "checkpoint_sha256.csv", index=False, encoding="utf-8-sig")
    return result


def process(ablation, samples, commit, source, started):
    global FOLD_MAP
    directory = OUT / ablation
    split, FOLD_MAP = split_map(directory)
    views = make_view_manifest(samples, FOLD_MAP)
    views.to_csv(directory / "sample_view_manifest.csv", index=False, encoding="utf-8-sig")
    config_hash = resolved_config(directory / "resolved_config.yaml", source)
    split_path = directory / "split_manifest.csv"
    split_hash = sha256(split_path)
    originals, tta, thresholds = [], [], []
    for outer in sorted(set(FOLD_MAP.values())):
        bundle_path = directory / f"outer_fold_{outer}" / "outer_final_train" / "final_model_bundle.pt"
        networks, bundle = model.load_final_model_bundle(str(bundle_path), device=model.DEVICE)
        threshold, oof = original_threshold(ablation, outer, split, samples)
        keys = set(map(str, bundle["test_video_keys"]))
        test = samples[samples.video_key.isin(keys)].to_dict("records")
        records = predict_views(networks, test, bundle["stat_mean"], bundle["stat_std"],
                                model.RANDOM_SEED + outer * 500, f"{ablation}/outer{outer}/test")
        for name, selected in (("original_only", [r for r in records if r["is_original"]]),
                               ("tta", records)):
            result = aggregate(selected, threshold)
            result.insert(0, "model", "fusion")
            result.insert(1, "ablation", ablation)
            result.insert(2, "analysis", name)
            result.insert(3, "outer_fold", outer)
            result["threshold_source"] = "inner_oof_original_only"
            result["threshold_objective"] = model.THRESHOLD_OBJECTIVE
            (originals if name == "original_only" else tta).append(result)
        thresholds.append({"outer_fold": outer, "original_only_threshold": threshold,
                           "tta_threshold": threshold, "n_inner_oof_videos": len(oof),
                           "bundle": str(bundle_path.relative_to(OUT))})
    original_all = pd.concat(originals, ignore_index=True)
    tta_all = pd.concat(tta, ignore_index=True)
    original_all.to_csv(directory / "predictions_original_only.csv", index=False, encoding="utf-8-sig")
    tta_all.to_csv(directory / "predictions_tta.csv", index=False, encoding="utf-8-sig")
    hashes = checkpoint_hashes(directory, ablation, config_hash, split_hash, commit)
    report_path = directory / "runtime_report.json"
    report_path.write_text(json.dumps(runtime_report(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {"model": "fusion", "ablation": ablation,
                "config_file": str((directory / "resolved_config.yaml").resolve()),
                "config_sha256": config_hash,
                "training_manifest": str(split_path.resolve()),
                "training_manifest_sha256": split_hash, "code_commit": commit,
                "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
                "threshold_objective": model.THRESHOLD_OBJECTIVE, "thresholds": thresholds,
                "runtime_report": str(report_path.resolve()),
                "checkpoint_sha256": str((directory / "checkpoint_sha256.csv").resolve()),
                "outputs": {"original_only": str((directory / "predictions_original_only.csv").resolve()),
                            "tta": str((directory / "predictions_tta.csv").resolve()),
                            "sample_view_manifest": str((directory / "sample_view_manifest.csv").resolve())},
                "checkpoint_count": len(hashes)}
    (directory / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    model.NUM_WORKERS = 0
    started = datetime.now(timezone.utc).isoformat()
    commit = git_commit()
    source = ROOT / "yaml" / "fusion.yaml"
    samples = samples_frame()
    lock = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                          capture_output=True, text=True, check=False).stdout
    (OUT / "requirements-lock.txt").write_text(lock, encoding="utf-8")
    manifests = []
    for ablation in ABLATIONS:
        print(f"\n===== audit {ablation} =====")
        result = process(ablation, samples, commit, source, started)
        (OUT / ablation / "requirements-lock.txt").write_text(lock, encoding="utf-8")
        manifests.append(result)
    (OUT / "run_manifest.json").write_text(
        json.dumps({"model": "fusion", "ablations": list(ABLATIONS),
                    "code_commit": commit, "started_at": started,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "requirements_lock": str((OUT / "requirements-lock.txt").resolve()),
                    "runs": manifests}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print("\nFusion 审计输出已完成。")


if __name__ == "__main__":
    main()
