# -*- coding: utf-8 -*-
"""Fusion 模型的独立 Group-out 训练入口。

"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import train_fusion as model
from group_out_common import (
    save_group_predictions,
    validate_group_table,
)


FUSION_ROOT_DIR = model.ROOT_DIR
LEAVE_DATE_MANIFEST_PATH = (
    "/home/wxy/Classification/syy/syy/strock_test/OCTA_pytorch/"
    "OCTA_Fusion/feature_out/leave_date.csv"
)
OUTPUT_ROOT = "./output/fusion_group_out_results"
GROUP_TYPES = {"date": "date"}
EXPECTED_DATES = {"2025-10-28", "2025-11-01", "2025-11-03"}
ABLATION_MODE = "full"


def load_leave_date_manifest(manifest_path):
    manifest = pd.read_csv(
        manifest_path,
        dtype={"animal_id": str, "video_key": str, "date": str},
    )
    manifest.columns = manifest.columns.astype(str).str.strip()
    required = {"animal_id", "video_key", "label", "group", "date"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"leave_date.csv 缺少字段：{sorted(missing)}")

    for column in ("animal_id", "video_key", "date"):
        manifest[column] = manifest[column].astype(str).str.strip()
    manifest["label"] = manifest["label"].astype(int)
    manifest["group"] = manifest["group"].astype(int)

    if manifest["video_key"].duplicated().any():
        duplicated = manifest.loc[
            manifest["video_key"].duplicated(keep=False), "video_key"
        ].tolist()
        raise ValueError(f"leave_date.csv 存在重复视频：{duplicated[:10]}")
    if set(manifest["group"]) != {1, 2, 3}:
        raise ValueError("leave_date.csv 的 group 必须恰好为 1、2、3")
    if set(manifest["date"]) != EXPECTED_DATES:
        raise ValueError(
            "leave_date.csv 的日期必须恰好为："
            f"{sorted(EXPECTED_DATES)}"
        )
    if not manifest.groupby("group")["date"].nunique().eq(1).all():
        raise ValueError("leave_date.csv 中同一 group 对应了多个日期")
    if not manifest.groupby("date")["group"].nunique().eq(1).all():
        raise ValueError("leave_date.csv 中同一日期对应了多个 group")
    return manifest


def load_samples():
    samples = model.collect_samples(FUSION_ROOT_DIR)
    if not samples:
        raise FileNotFoundError(f"没有找到 Fusion 样本：{FUSION_ROOT_DIR}")
    sample_frame = pd.DataFrame(samples)
    manifest = load_leave_date_manifest(LEAVE_DATE_MANIFEST_PATH)

    sample_keys = set(sample_frame["video_key"].astype(str))
    manifest_keys = set(manifest["video_key"])
    if sample_keys != manifest_keys:
        missing = sorted(sample_keys - manifest_keys)
        extra = sorted(manifest_keys - sample_keys)
        raise ValueError(
            "Fusion 数据与 leave_date.csv 视频集合不一致："
            f"清单缺少={missing[:10]}，清单多出={extra[:10]}"
        )

    metadata = manifest[["video_key", "label", "group", "date"]].rename(
        columns={"label": "manifest_label"}
    )
    sample_frame = sample_frame.merge(
        metadata,
        on="video_key",
        how="left",
        validate="many_to_one",
    )
    label_mismatch = sample_frame["label"].astype(int).ne(
        sample_frame["manifest_label"].astype(int)
    )
    if label_mismatch.any():
        bad = sample_frame.loc[label_mismatch, "video_key"].unique().tolist()
        raise ValueError(f"Fusion 数据与 leave_date.csv 标签不一致：{bad[:10]}")
    sample_frame = sample_frame.drop(columns="manifest_label")
    return sample_frame


def build_video_meta(sample_frame, group_column):
    group_counts = sample_frame.groupby("video_key")[group_column].nunique()
    if group_counts.max() > 1:
        bad = group_counts[group_counts > 1].index.tolist()
        raise ValueError(
            f"同一视频对应多个 {group_column}，无法进行 Group-out：{bad[:10]}"
        )
    video_meta = model.build_video_table(sample_frame)
    group_meta = (
        sample_frame[["video_key", group_column]]
        .drop_duplicates("video_key")
        .copy()
    )
    return video_meta.merge(
        group_meta,
        on="video_key",
        how="left",
        validate="one_to_one",
    )


def select_training_configuration(df_train, train_video_meta, group_index, output_dir):
    class_counts = train_video_meta["label"].value_counts()
    n_splits = min(model.INNER_N_FOLD, int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("Group-out 训练集内部至少需要每类 2 个视频")

    inner_cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=model.RANDOM_SEED + group_index * 100,
    )
    inner_parts = []
    selected_epochs = []

    for inner_index, (fit_index, val_index) in enumerate(
        inner_cv.split(
            train_video_meta,
            train_video_meta["label"],
            groups=train_video_meta["video_key"],
        ),
        start=1,
    ):
        fit_keys = set(train_video_meta.iloc[fit_index]["video_key"])
        val_keys = set(train_video_meta.iloc[val_index]["video_key"])
        df_fit = df_train[df_train["video_key"].isin(fit_keys)].copy()
        df_val = df_train[df_train["video_key"].isin(val_keys)].copy()
        fit_samples = df_fit.to_dict("records")
        val_samples = df_val.to_dict("records")
        stat_mean, stat_std = model.compute_stat_scaler(fit_samples)
        inner_dir = os.path.join(
            output_dir,
            "inner",
            f"inner_fold_{inner_index}",
        )
        checkpoints, best_epoch = model.train_with_validation(
            train_samples=fit_samples,
            val_samples=val_samples,
            stat_mean=stat_mean,
            stat_std=stat_std,
            save_dir=inner_dir,
            seed_offset=group_index * 1000 + inner_index * 10,
            ablation=ABLATION_MODE,
            outer_fold=group_index,
            inner_fold=inner_index,
        )
        selected_epochs.append(best_epoch)
        val_dataset = model.EventDataset(
            val_samples,
            is_train=False,
            stat_mean=stat_mean,
            stat_std=stat_std,
        )
        val_loader = model.make_loader(
            val_dataset,
            model.BATCH_SIZE,
            seed=model.RANDOM_SEED + group_index * 100 + inner_index,
        )
        _, val_video = model.ensemble_eval(
            model.EventFusionNet,
            checkpoints,
            val_loader,
            threshold=0.5,
            ablation=ABLATION_MODE,
        )
        inner_parts.append(val_video)

    inner_oof = pd.concat(inner_parts, ignore_index=True)
    if inner_oof["video_key"].duplicated().any():
        raise AssertionError("Group-out inner OOF 出现重复视频")
    threshold, selection_metrics = model.search_best_threshold(inner_oof)
    return threshold, max(1, int(round(float(np.median(selected_epochs))))), selection_metrics


def run_one_group_type(sample_frame, group_type, group_column):
    groups = validate_group_table(sample_frame, group_column)
    video_meta = build_video_meta(sample_frame, group_column)
    output_dir = Path(OUTPUT_ROOT) / group_type
    rows = []

    for group_index, held_out_group in enumerate(groups, start=1):
        print(
            f"\n========== Fusion {group_type}: "
            f"held-out {held_out_group} ({group_index}/{len(groups)}) =========="
        )
        train_keys = set(
            video_meta.loc[
                video_meta[group_column].astype(str) != str(held_out_group),
                "video_key",
            ]
        )
        test_keys = set(
            video_meta.loc[
                video_meta[group_column].astype(str) == str(held_out_group),
                "video_key",
            ]
        )
        df_train = sample_frame[sample_frame["video_key"].isin(train_keys)].copy()
        df_test = sample_frame[sample_frame["video_key"].isin(test_keys)].copy()
        train_video_meta = video_meta[
            video_meta["video_key"].isin(train_keys)
        ].copy()
        if train_video_meta["label"].nunique() < 2:
            raise ValueError(
                f"留出 {held_out_group} 后训练集只有一个类别，无法训练"
            )

        held_out_dir = os.path.join(
            str(output_dir),
            "checkpoints",
            f"held_out_{group_index:03d}",
        )
        threshold, final_epochs, _ = select_training_configuration(
            df_train,
            train_video_meta,
            group_index,
            held_out_dir,
        )
        train_samples = df_train.to_dict("records")
        test_samples = df_test.to_dict("records")
        stat_mean, stat_std = model.compute_stat_scaler(train_samples)
        final_dir = os.path.join(held_out_dir, "final")
        final_checkpoints = model.train_final_model(
            train_samples=train_samples,
            stat_mean=stat_mean,
            stat_std=stat_std,
            epochs=final_epochs,
            save_dir=final_dir,
            seed=model.RANDOM_SEED + group_index * 2000,
            ablation=ABLATION_MODE,
        )
        bundle_path = model.save_final_model_bundle(
            final_ckpts=final_checkpoints,
            save_dir=final_dir,
            ablation=ABLATION_MODE,
            stat_mean=stat_mean,
            stat_std=stat_std,
            threshold=threshold,
            final_epochs=final_epochs,
            outer_fold_idx=group_index,
            seed=model.RANDOM_SEED + group_index * 2000,
            test_video_keys=sorted(str(key) for key in test_keys),
        )

        test_dataset = model.EventDataset(
            test_samples,
            is_train=False,
            stat_mean=stat_mean,
            stat_std=stat_std,
        )
        test_loader = model.make_loader(
            test_dataset,
            model.BATCH_SIZE,
            seed=model.RANDOM_SEED + group_index * 500,
        )
        _, test_video = model.ensemble_eval(
            model.EventFusionNet,
            final_checkpoints,
            test_loader,
            threshold=threshold,
            ablation=ABLATION_MODE,
        )
        prediction = (
            test_video["agg_prob"].to_numpy(dtype=np.float64) >= threshold
        ).astype(np.int64)
        for key, label, probability, pred in zip(
            test_video["video_key"].astype(str),
            test_video["label"].astype(int),
            test_video["agg_prob"].astype(float),
            prediction,
        ):
            rows.append(
                {
                    "group_type": group_type,
                    "held_out_group": str(held_out_group),
                    "animal_id": key,
                    "label": int(label),
                    "probability": float(probability),
                    "threshold": float(threshold),
                    "prediction": int(pred),
                }
            )
        print(f"保存模型：{bundle_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_group_predictions(
        rows,
        output_dir / "leave_{}_out_predictions.csv".format(group_type),
    )


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    model.SAVE_ROOT = OUTPUT_ROOT
    sample_frame = load_samples()
    for group_type, group_column in GROUP_TYPES.items():
        run_one_group_type(sample_frame, group_type, group_column)
    print(f"Fusion Group-out 结果已保存到：{OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
