import os
import re
import random
import math
import hashlib
import json
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from einops import rearrange


# ============================================================
# Configuration
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT_DIR = "/home/wxy/Classification/syy/syy/strock_test/OCTA_pytorch/cpu/output_filter_event_rename"
SAVE_ROOT = "./output"

ORIG_H, ORIG_W = 1216, 1936
IMG_H, IMG_W = 64, 64
TIME_WINDOW = 0.02
SEQ_LEN = 60
BATCH_SIZE = 8
EPOCHS = 120
LR = 2e-4
WARMUP_EPOCH = 10
RANDOM_SEED = 42
N_FOLD = 5
INNER_N_FOLD = 5
THRESHOLD_OBJECTIVE = "balanced_acc"

WEIGHT_DECAY = 1e-3
FOCAL_GAMMA = 1.5
FOCAL_ALPHA = [0.55, 0.45]
TOP_K_CKPT = 3
MIN_DELTA = 0.002
MAX_SEG_PER_VIDEO = 4
EARLY_STOP_PATIENCE = 15

AGG_MODE = "median"
TOPK_NUM = 6
NUM_WORKERS = 4
BOOTSTRAP_REPS = 2000
CALIBRATION_BINS = 10
ABLATION_MODES = ("full", "wo_frame", "wo_stat")
RUN_START_TIME = ""
EPOCH_METRIC_COLUMNS = [
    "model", "ablation", "outer_fold", "inner_fold", "seed", "epoch",
    "train_loss", "val_loss", "val_auc", "val_ap",
    "val_balanced_accuracy", "learning_rate", "checkpoint_saved",
]
RUN_MANIFEST_COLUMNS = [
    "run_id", "model", "ablation", "outer_fold", "seed", "config_file",
    "config_sha256", "training_manifest_sha256", "code_commit",
    "start_time", "end_time", "selected_epoch", "selected_threshold",
    "threshold_objective", "checkpoint_path", "relative_path", "bytes",
    "sha256",
]
PREDICTION_COLUMNS = [
    "model", "ablation", "animal_id", "label", "outer_fold",
    "probability", "fold_threshold", "prediction", "threshold_objective",
    "checkpoint_id",
]
CONFIG_SNAPSHOT_PATH = ""
CONFIG_SHA256 = ""
CODE_COMMIT = ""


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# Loss and sampling
# ============================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        p = F.softmax(logits, dim=-1)
        p_t = p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        loss = ce * ((1.0 - p_t) ** self.gamma)

        if self.alpha is not None:
            alpha = torch.as_tensor(
                self.alpha, device=logits.device, dtype=logits.dtype
            )
            loss = loss * alpha.gather(0, targets)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class VideoBalanceSampler(Sampler):
    def __init__(self, data_source, max_seg_per_video=8, rng_seed=None):
        self.data_source = data_source
        self.max_seg_per_video = max_seg_per_video
        self.rng = np.random.default_rng(rng_seed)
        self.video_indices = {}
        for idx, item in enumerate(data_source):
            self.video_indices.setdefault(item["video_key"], []).append(idx)

    def __iter__(self):
        selected = []
        for indices in self.video_indices.values():
            if len(indices) > self.max_seg_per_video:
                chosen = self.rng.choice(
                    indices, size=self.max_seg_per_video, replace=False
                ).tolist()
                selected.extend(chosen)
            else:
                selected.extend(indices)
        self.rng.shuffle(selected)
        return iter(selected)

    def __len__(self):
        return sum(
            min(len(indices), self.max_seg_per_video)
            for indices in self.video_indices.values()
        )


# ============================================================
# Event preprocessing
# ============================================================
def get_original_video_key(filename):
    key = os.path.splitext(os.path.basename(filename))[0]
    return re.sub(
        r"(?:_aug|_augmentation)[-_]?\d+$",
        "",
        key,
        flags=re.IGNORECASE,
    )


def load_event_csv(file_path):
    try:
        df = pd.read_csv(file_path)
        required_cols = {"timestamp(s)", "x", "y", "polarity"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"missing cols: {sorted(missing)}")

        df = df.dropna(subset=list(required_cols)).copy()
        df = df.sort_values("timestamp(s)").reset_index(drop=True)
        t = df["timestamp(s)"].astype(np.float32).values
        x = df["x"].astype(np.int32).values
        y = df["y"].astype(np.int32).values
        p = df["polarity"].astype(np.float32).values

        unique_p = set(np.unique(p).tolist())
        if not unique_p.issubset({-1.0, 1.0}):
            raise ValueError(
                f"polarity not in [-1, 1], got {sorted(unique_p)}"
            )
        return t, x, y, p
    except Exception as exc:
        print(f"[WARN] skip bad file {file_path}: {exc}")
        return None


def build_event_frames(
    t,
    x,
    y,
    p,
    orig_h=ORIG_H,
    orig_w=ORIG_W,
    h=IMG_H,
    w=IMG_W,
    window=TIME_WINDOW,
    seq_len=SEQ_LEN,
):
    if t is None or len(t) == 0:
        return np.zeros((seq_len, 2, h, w), dtype=np.float32)

    t_start = float(t[0])
    t_end = float(t[-1])
    duration = max(t_end - t_start, 1e-8)
    actual_window = max(window, duration / seq_len)
    frames = []

    for frame_idx in range(seq_len):
        curr_t = t_start + frame_idx * actual_window
        next_t = curr_t + actual_window
        if frame_idx == seq_len - 1:
            mask = (t >= curr_t) & (t <= t_end)
        else:
            mask = (t >= curr_t) & (t < next_t)

        frame = np.zeros((2, h, w), dtype=np.float32)
        if np.any(mask):
            xi = (x[mask] / max(orig_w - 1, 1)) * (w - 1)
            yi = (y[mask] / max(orig_h - 1, 1)) * (h - 1)
            xi = np.clip(xi, 0, w - 1).astype(np.int64)
            yi = np.clip(yi, 0, h - 1).astype(np.int64)
            pi = p[mask]
            pos_mask = pi > 0
            neg_mask = pi < 0
            np.add.at(frame[0], (yi[pos_mask], xi[pos_mask]), 1.0)
            np.add.at(frame[1], (yi[neg_mask], xi[neg_mask]), 1.0)
        frames.append(frame)

    return np.stack(frames, axis=0)


def extract_stat_features(t, x, y, p):
    if t is None or len(t) == 0:
        return np.zeros(12, dtype=np.float32)

    total = len(t)
    pos_cnt = int(np.sum(p > 0))
    neg_cnt = int(np.sum(p < 0))
    pos_ratio = pos_cnt / max(total, 1e-8)
    if total > 1:
        dt = np.diff(t)
        dt_mean = float(np.mean(dt))
        dt_std = float(np.std(dt))
        dt_max = float(np.max(dt))
        switch = int(np.sum(np.abs(np.diff(p)) > 1.1))
    else:
        dt_mean = dt_std = dt_max = 0.0
        switch = 0

    return np.array(
        [
            total,
            pos_cnt,
            neg_cnt,
            pos_ratio,
            dt_mean,
            dt_std,
            dt_max,
            float(np.mean(x)),
            float(np.std(x)),
            float(np.mean(y)),
            float(np.std(y)),
            switch,
        ],
        dtype=np.float32,
    )


class EventDataset(Dataset):
    def __init__(self, sample_list, is_train=True, stat_mean=None, stat_std=None):
        self.samples = sample_list
        self.is_train = is_train
        self.stat_mean = stat_mean
        self.stat_std = stat_std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        info = self.samples[idx]
        parsed = load_event_csv(info["path"])
        if parsed is None:
            raise RuntimeError(f"invalid event CSV reached Dataset: {info['path']}")

        t, x, y, p = parsed
        frame_seq = build_event_frames(t, x, y, p)
        stat_feat = extract_stat_features(t, x, y, p)
        if self.stat_mean is not None and self.stat_std is not None:
            stat_feat = (stat_feat - self.stat_mean) / (self.stat_std + 1e-8)

        return (
            torch.from_numpy(frame_seq),
            torch.from_numpy(stat_feat),
            torch.tensor(int(info["label"]), dtype=torch.long),
            info["video_key"],
        )


# ============================================================
# Model
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class EventFrameBranch(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.conv3d = nn.Sequential(
            nn.Conv3d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.GELU(),
            nn.MaxPool3d(2),
            nn.Dropout3d(0.15),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.GELU(),
            nn.MaxPool3d(2),
            nn.Dropout3d(0.15),
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.GELU(),
            nn.MaxPool3d(2),
        )
        self.proj = nn.Linear(128 * 8 * 8, 256)
        self.pos_enc = PositionalEncoding(256)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            batch_first=True,
            dropout=0.35,
        )
        self.trans_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.out = nn.Sequential(nn.Linear(256, out_dim), nn.Dropout(0.2))

    def forward(self, x):
        x = rearrange(x, "b t c h w -> b c t h w")
        x = self.conv3d(x)
        x = rearrange(x, "b c t h w -> b t (c h w)")
        x = self.proj(x)
        x = self.pos_enc(x)
        x = self.trans_encoder(x)
        return self.out(torch.mean(x, dim=1))


class StatBranch(nn.Module):
    def __init__(self, feat_dim=12, out_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, feat):
        return self.mlp(feat)


class AdaptiveFusion(nn.Module):
    def __init__(self, feat_dim=256, n_branches=3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * n_branches, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_branches),
        )

    def forward(self, features):
        concat = torch.cat(features, dim=-1)
        weights = torch.softmax(self.gate(concat), dim=-1)
        fused = torch.zeros_like(features[0])
        for idx, feature in enumerate(features):
            fused = fused + weights[..., idx : idx + 1] * feature
        return fused


class EventFusionNet(nn.Module):
    VALID_ABLATIONS = set(ABLATION_MODES)

    def __init__(self, ablation="full"):
        super().__init__()
        if ablation not in self.VALID_ABLATIONS:
            raise ValueError(
                f"unknown ablation {ablation}; expected one of "
                f"{sorted(self.VALID_ABLATIONS)}"
            )
        self.ablation = ablation
        self.use_frame = ablation != "wo_frame"
        self.use_stat = ablation != "wo_stat"

        if self.use_frame:
            self.branch_a = EventFrameBranch(out_dim=256)
        if self.use_stat:
            self.branch_b = StatBranch(feat_dim=12, out_dim=256)

        n_branches = int(self.use_frame) + int(self.use_stat)
        self.fusion = AdaptiveFusion(256, n_branches=n_branches)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.55),
            nn.Linear(128, 2),
        )

    def forward(self, frame_seq, stat_feat):
        features = []
        if self.use_frame:
            features.append(self.branch_a(frame_seq))
        if self.use_stat:
            features.append(self.branch_b(stat_feat))
        return self.head(self.fusion(features))


# ============================================================
# Evaluation
# ============================================================
def agg_func(df_group):
    probs = df_group["prob"].to_numpy(dtype=np.float32)
    if len(probs) == 0:
        return float("nan")
    if AGG_MODE == "topk_mean":
        k = min(TOPK_NUM, len(probs))
        return float(np.mean(np.sort(probs)[-k:]))
    return float(np.median(probs))


def build_video_df(record_list):
    if len(record_list) == 0:
        raise ValueError("evaluation records are empty")

    df_seg = pd.DataFrame(record_list)
    rows = []
    for video_key, group in df_seg.groupby("video_key", sort=False):
        labels = group["label"].unique()
        if len(labels) != 1:
            raise ValueError(f"video {video_key} has multiple labels: {labels}")
        rows.append(
            {
                "video_key": video_key,
                "label": int(labels[0]),
                "agg_prob": agg_func(group),
            }
        )
    return df_seg, pd.DataFrame(rows)


def safe_roc_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_prob))


def safe_ap(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(average_precision_score(y_true, y_prob))


def calc_video_metrics(df_video, threshold):
    y_true = df_video["label"].to_numpy()
    y_prob = df_video["agg_prob"].to_numpy()
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return {
        "vid_acc": float(np.mean(y_pred == y_true)),
        "vid_auc": safe_roc_auc(y_true, y_prob),
        "vid_prauc": safe_ap(y_true, y_prob),
        "vid_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "vid_bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "vid_sensitivity": float(tp / max(tp + fn, 1)),
        "vid_specificity": float(tn / max(tn + fp, 1)),
        "threshold": float(threshold),
    }


def search_best_threshold(df_video):
    y_true = df_video["label"].to_numpy()
    y_prob = df_video["agg_prob"].to_numpy()
    best_score = None
    best_thr = 0.5

    for threshold in np.arange(0.0, 1.001, 0.01):
        pred = (y_prob >= threshold).astype(int)
        acc = float(np.mean(pred == y_true))
        f1_value = float(f1_score(y_true, pred, zero_division=0))
        bal_acc = float(balanced_accuracy_score(y_true, pred))
        if THRESHOLD_OBJECTIVE == "balanced_acc":
            objective = bal_acc
        elif THRESHOLD_OBJECTIVE == "f1":
            objective = f1_value
        else:
            objective = acc

        score_tuple = (
            objective,
            f1_value,
            bal_acc,
            acc,
            -abs(float(threshold) - 0.5),
        )
        if best_score is None or score_tuple > best_score:
            best_score = score_tuple
            best_thr = float(threshold)

    return best_thr, {
        "selection_acc": best_score[3],
        "selection_f1": best_score[1],
        "selection_bal_acc": best_score[2],
    }


@torch.no_grad()
def ensemble_eval(model_cls, ckpt_list, loader, threshold=0.5, ablation="full"):
    models = []
    for item in ckpt_list:
        ckpt_path = item[3]
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        model = model_cls(ablation=ablation).to(DEVICE)
        state_dict = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        models.append(model)

    records = []
    for frame_seq, stat_feat, label, video_keys in tqdm(
        loader, desc="ensemble_eval"
    ):
        frame_seq = frame_seq.to(DEVICE)
        stat_feat = stat_feat.to(DEVICE)

        logits = [model(frame_seq, stat_feat) for model in models]
        logits_avg = torch.stack(logits, dim=0).mean(dim=0)
        prob = F.softmax(logits_avg, dim=-1)[:, 1].cpu().numpy()
        labels = label.cpu().numpy()
        for pr, lb, key in zip(prob, labels, video_keys):
            records.append(
                {"video_key": key, "label": int(lb), "prob": float(pr)}
            )

    _, df_video = build_video_df(records)
    return calc_video_metrics(df_video, threshold), df_video


# ============================================================
# Data and loaders
# ============================================================
def collect_samples(root):
    samples = []
    skipped = 0
    for label, folder in enumerate(["0", "1"]):
        folder_path = os.path.join(root, folder)
        if not os.path.isdir(folder_path):
            continue
        for filename in sorted(os.listdir(folder_path)):
            if not filename.endswith(".csv"):
                continue
            fullpath = os.path.join(folder_path, filename)
            if load_event_csv(fullpath) is None:
                skipped += 1
                continue
            samples.append(
                {
                    "path": fullpath,
                    "label": label,
                    "video_key": get_original_video_key(filename),
                    "filename": filename,
                }
            )
    if skipped:
        print(f"[WARN] skipped {skipped} invalid CSV files")
    return samples


def build_video_table(df_samples):
    check = df_samples.groupby("video_key")["label"].nunique()
    bad = check[check > 1].index.tolist()
    if bad:
        raise ValueError(f"multi-label videos: {bad[:10]}")
    return df_samples.groupby("video_key", as_index=False).agg(
        label=("label", "first")
    )


def save_split_manifest(video_meta, output_path):
    """保存 outer/inner 的固定视频级划分清单。"""
    video_meta = video_meta.sort_values("video_key").reset_index(drop=True)
    rows = []
    label_map = dict(
        zip(video_meta["video_key"].astype(str), video_meta["label"].astype(int))
    )

    outer_cv = StratifiedGroupKFold(
        n_splits=N_FOLD,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(
        outer_cv.split(
            video_meta,
            video_meta["label"],
            groups=video_meta["video_key"],
        ),
        start=1,
    ):
        outer_train = video_meta.iloc[outer_train_idx].reset_index(drop=True)
        outer_test = video_meta.iloc[outer_test_idx].reset_index(drop=True)

        for key in outer_test["video_key"].astype(str):
            rows.append(
                {
                    "animal_id": key,
                    "video_key": key,
                    "label": label_map[key],
                    "outer_fold": outer_fold,
                    "role": "outer_test",
                    "inner_fold": "",
                    "split_seed": RANDOM_SEED,
                    "split_version": "sgkf_v1",
                }
            )

        n_inner = min(
            INNER_N_FOLD,
            int(outer_train["label"].value_counts().min()),
        )
        inner_cv = StratifiedGroupKFold(
            n_splits=n_inner,
            shuffle=True,
            random_state=RANDOM_SEED + outer_fold * 100,
        )

        for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
            inner_cv.split(
                outer_train,
                outer_train["label"],
                groups=outer_train["video_key"],
            ),
            start=1,
        ):
            for role, indices in (
                ("inner_train", inner_train_idx),
                ("inner_val", inner_val_idx),
            ):
                for key in outer_train.iloc[indices]["video_key"].astype(str):
                    rows.append(
                        {
                            "animal_id": key,
                            "video_key": key,
                            "label": label_map[key],
                            "outer_fold": outer_fold,
                            "role": role,
                            "inner_fold": inner_fold,
                            "split_seed": RANDOM_SEED + outer_fold * 100,
                            "split_version": "sgkf_v1",
                        }
                    )

    pd.DataFrame(rows).to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )


def sha256_file(file_path):
    """计算文件 SHA-256。"""
    digest = hashlib.sha256()
    with open(file_path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit():
    """获取当前代码所在 Git 仓库的完整 commit。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=False,
        )
        commit = result.stdout.strip()
        return commit if commit else "not_available"
    except (OSError, subprocess.SubprocessError):
        return "not_available"


def build_config_snapshot():
    """收集本次训练使用的配置。"""
    config_names = [
        "ROOT_DIR", "SAVE_ROOT", "MAX_POINTS", "ORIG_H", "ORIG_W",
        "IMG_H", "IMG_W", "TIME_WINDOW", "SEQ_LEN", "BATCH_SIZE",
        "EPOCHS", "LR", "WARMUP_EPOCH", "RANDOM_SEED", "N_FOLD",
        "INNER_N_FOLD", "THRESHOLD_OBJECTIVE", "WEIGHT_DECAY",
        "FOCAL_GAMMA", "FOCAL_ALPHA", "TOP_K_CKPT", "MIN_DELTA",
        "MAX_SEG_PER_VIDEO", "EARLY_STOP_PATIENCE", "AGG_MODE", "TOPK_NUM",
        "NUM_WORKERS", "BOOTSTRAP_REPS", "CALIBRATION_BINS",
        "ABLATION_MODES",
    ]
    config = {"source_file": os.path.abspath(__file__)}
    for name in config_names:
        if name not in globals():
            continue
        value = globals()[name]
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, torch.device):
            value = str(value)
        config[name] = value
    return config


def prepare_run_metadata():
    """生成配置快照、配置 SHA-256 和代码 commit。"""
    global CONFIG_SNAPSHOT_PATH, CONFIG_SHA256, CODE_COMMIT

    os.makedirs(SAVE_ROOT, exist_ok=True)
    config_path = os.path.abspath(
        os.path.join(SAVE_ROOT, "config_snapshot.json")
    )
    with open(config_path, "w", encoding="utf-8") as file_obj:
        json.dump(
            build_config_snapshot(),
            file_obj,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=str,
        )
        file_obj.write("\n")

    CONFIG_SNAPSHOT_PATH = config_path
    CONFIG_SHA256 = sha256_file(config_path)
    CODE_COMMIT = get_git_commit()


def save_run_manifest(summary, output_root, ablation):
    """保存正式运行清单、模型文件哈希并清理重复列。"""
    global CONFIG_SNAPSHOT_PATH, CONFIG_SHA256, CODE_COMMIT

    if not CONFIG_SNAPSHOT_PATH:
        prepare_run_metadata()

    model_paths = []
    for relative_model_path in summary["model_bundle"].astype(str):
        model_path = os.path.abspath(
            os.path.join(output_root, relative_model_path)
        )
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"模型文件不存在：{model_path}")
        model_paths.append(model_path)

    training_manifest_path = os.path.abspath(
        os.path.join(output_root, "split_manifest.csv")
    )
    if not os.path.isfile(training_manifest_path):
        raise FileNotFoundError(
            f"训练划分清单不存在：{training_manifest_path}"
        )

    required = pd.DataFrame({
        "run_id": [
            f"fusion_{ablation}_outer_fold_{int(fold)}"
            for fold in summary["outer_fold"]
        ],
        "model": "fusion",
        "ablation": ablation,
        "outer_fold": summary["outer_fold"].astype(int),
        "seed": RANDOM_SEED,
        "config_file": CONFIG_SNAPSHOT_PATH,
        "config_sha256": CONFIG_SHA256,
        "training_manifest_sha256": sha256_file(training_manifest_path),
        "code_commit": CODE_COMMIT,
        "start_time": RUN_START_TIME,
        "end_time": datetime.now().isoformat(timespec="seconds"),
        "selected_epoch": summary["final_epochs"],
        "selected_threshold": summary["threshold"],
        "threshold_objective": THRESHOLD_OBJECTIVE,
        "checkpoint_path": model_paths,
        "relative_path": [
            os.path.relpath(path, SAVE_ROOT).replace(os.sep, "/")
            for path in model_paths
        ],
        "bytes": [os.path.getsize(path) for path in model_paths],
        "sha256": [sha256_file(path) for path in model_paths],
    })

    # 仅补充正式字段中不存在的列，避免 concat 产生重复列。
    extras = summary.drop(
        columns=["threshold"],
        errors="ignore",
    ).reset_index(drop=True)
    manifest = required.copy()
    for column in extras.columns:
        if column not in manifest.columns:
            manifest[column] = extras[column].to_numpy()

    manifest = manifest.loc[:, ~manifest.columns.duplicated()]
    ordered_columns = RUN_MANIFEST_COLUMNS + [
        column for column in manifest.columns
        if column not in RUN_MANIFEST_COLUMNS
    ]
    manifest = manifest[ordered_columns]

    logs_dir = os.path.join(output_root, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    manifest.to_csv(
        os.path.join(logs_dir, "run_manifest.csv"),
        index=False,
        encoding="utf-8",
    )

    global_path = os.path.join(SAVE_ROOT, "logs", "run_manifest.csv")
    os.makedirs(os.path.dirname(global_path), exist_ok=True)
    header = not os.path.exists(global_path) or os.path.getsize(global_path) == 0
    manifest.to_csv(
        global_path,
        mode="a",
        header=header,
        index=False,
        encoding="utf-8",
    )


def consolidate_epoch_metrics():
    rows = []
    for root, _, filenames in os.walk(SAVE_ROOT):
        if os.path.abspath(root) == os.path.abspath(os.path.join(SAVE_ROOT, "logs")):
            continue
        if "epoch_metrics.csv" not in filenames:
            continue
        path = os.path.join(root, "epoch_metrics.csv")
        try:
            epoch_frame = pd.read_csv(path)
            epoch_frame = epoch_frame.loc[
                :, ~epoch_frame.columns.duplicated()
            ]
            rows.append(epoch_frame)
        except (OSError, pd.errors.EmptyDataError):
            continue
    logs_dir = os.path.join(SAVE_ROOT, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    combined = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    combined = combined.loc[:, ~combined.columns.duplicated()]
    for column in EPOCH_METRIC_COLUMNS:
        if column not in combined.columns:
            combined[column] = np.nan
    combined[EPOCH_METRIC_COLUMNS].to_csv(
        os.path.join(logs_dir, "epoch_metrics.csv"),
        index=False,
        encoding="utf-8",
    )


def rows_by_video_keys(df_samples, video_keys):
    return df_samples[df_samples["video_key"].isin(set(video_keys))].copy()


def make_loader(dataset, batch_size, seed, sampler=None):
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "generator": generator,
        "shuffle": False,
    }
    if sampler is not None:
        kwargs["sampler"] = sampler
    return DataLoader(**kwargs)


def compute_stat_scaler(samples):
    features = []
    for sample in samples:
        parsed = load_event_csv(sample["path"])
        if parsed is None:
            raise RuntimeError(f"invalid event CSV: {sample['path']}")
        features.append(extract_stat_features(*parsed))
    feature_stack = np.stack(features, axis=0)
    return feature_stack.mean(axis=0), feature_stack.std(axis=0)


# ============================================================
# Training
# ============================================================
def make_warmup_cosine_scheduler(opt, total_epochs):
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCH:
            return (epoch + 1) / max(WARMUP_EPOCH, 1)
        progress = (epoch - WARMUP_EPOCH) / max(
            total_epochs - WARMUP_EPOCH, 1
        )
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)


def clone_state_dict(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    for frame_seq, stat_feat, label, _ in tqdm(loader, desc="train"):
        frame_seq = frame_seq.to(DEVICE)
        stat_feat = stat_feat.to(DEVICE)
        label = label.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        logits = model(frame_seq, stat_feat)
        loss = loss_fn(logits, label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def _save_checkpoint(model, save_dir, epoch):
    path = os.path.join(save_dir, f"ep_{epoch}.pth")
    torch.save(clone_state_dict(model), path)
    return path


def save_final_model_bundle(
    final_ckpts,
    save_dir,
    ablation,
    stat_mean,
    stat_std,
    threshold,
    final_epochs,
    outer_fold_idx,
    seed,
    test_video_keys,
):
    """保存可离线复测的模型、预处理参数、阈值和模型配置。"""
    state_dicts = []
    checkpoint_paths = []
    for item in final_ckpts:
        checkpoint_path = item[3]
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"final checkpoint not found: {checkpoint_path}"
            )
        state_dicts.append(torch.load(checkpoint_path, map_location="cpu"))
        checkpoint_paths.append(os.path.basename(checkpoint_path))

    bundle = {
        "format_version": 1,
        "model_class": "EventFusionNet",
        "ablation": str(ablation),
        "model_state_dicts": state_dicts,
        "checkpoint_paths": checkpoint_paths,
        "stat_mean": np.asarray(stat_mean, dtype=np.float32).tolist(),
        "stat_std": np.asarray(stat_std, dtype=np.float32).tolist(),
        "threshold": float(threshold),
        "threshold_objective": THRESHOLD_OBJECTIVE,
        "threshold_grid": {
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
        },
        "final_epochs": int(final_epochs),
        "outer_fold": int(outer_fold_idx),
        "seed": int(seed),
        "test_video_keys": [str(key) for key in test_video_keys],
        "model_config": {
            "orig_h": int(ORIG_H),
            "orig_w": int(ORIG_W),
            "img_h": int(IMG_H),
            "img_w": int(IMG_W),
            "time_window": float(TIME_WINDOW),
            "seq_len": int(SEQ_LEN),
            "max_seg_per_video": int(MAX_SEG_PER_VIDEO),
            "agg_mode": str(AGG_MODE),
            "topk_num": int(TOPK_NUM),
            "top_k_ckpt": int(TOP_K_CKPT),
        },
    }
    bundle_path = os.path.join(save_dir, "final_model_bundle.pt")
    torch.save(bundle, bundle_path)
    return bundle_path


def load_final_model_bundle(bundle_path, device=None):
    """加载 final_model_bundle.pt，供离线推理脚本复用。"""
    target_device = device if device is not None else DEVICE
    bundle = torch.load(bundle_path, map_location="cpu")
    bundle["stat_mean"] = np.asarray(bundle["stat_mean"], dtype=np.float32)
    bundle["stat_std"] = np.asarray(bundle["stat_std"], dtype=np.float32)
    ablation = bundle["ablation"]
    models = []
    for state_dict in bundle["model_state_dicts"]:
        model = EventFusionNet(ablation=ablation).to(target_device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        models.append(model)
    return models, bundle


def _remove_non_selected_checkpoints(save_dir, keep_paths):
    keep_paths = set(keep_paths)
    for filename in os.listdir(save_dir):
        path = os.path.join(save_dir, filename)
        if filename.endswith(".pth") and os.path.isfile(path) and path not in keep_paths:
            os.unlink(path)


def train_with_validation(
    train_samples,
    val_samples,
    stat_mean,
    stat_std,
    save_dir,
    seed_offset,
    ablation="full",
    outer_fold=None,
    inner_fold=None,
):
    """Train an inner-fold model and select checkpoints using only inner-val."""
    if not val_samples:
        raise ValueError("validation samples are empty")

    os.makedirs(save_dir, exist_ok=True)
    for filename in os.listdir(save_dir):
        path = os.path.join(save_dir, filename)
        if filename.endswith(".pth") and os.path.isfile(path):
            os.unlink(path)

    seed = RANDOM_SEED + seed_offset
    seed_everything(seed)
    train_ds = EventDataset(train_samples, True, stat_mean, stat_std)
    val_ds = EventDataset(val_samples, False, stat_mean, stat_std)
    sampler = VideoBalanceSampler(
        train_samples,
        max_seg_per_video=MAX_SEG_PER_VIDEO,
        rng_seed=seed,
    )
    train_loader = make_loader(train_ds, BATCH_SIZE, seed, sampler=sampler)
    val_loader = make_loader(val_ds, BATCH_SIZE, seed + 1)

    model = EventFusionNet(ablation=ablation).to(DEVICE)
    loss_fn = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = make_warmup_cosine_scheduler(optimizer, EPOCHS)

    best_monitor = -float("inf")
    best_epoch = 1
    early_stop_count = 0
    candidates = []
    log_path = os.path.join(save_dir, "inner_train_log.txt")
    epoch_rows = []

    with open(log_path, "w", encoding="utf-8") as log_file:
        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
            val_loss = validation_loss_from_model(model, val_loader, loss_fn)
            val_metrics, _ = ensemble_eval_from_model(
                model, val_loader, threshold=0.5, desc="inner_val"
            )
            scheduler.step()

            bal_acc = val_metrics["vid_bal_acc"]
            prauc = val_metrics["vid_prauc"]
            bal_acc_for_sort = bal_acc if np.isfinite(bal_acc) else -float("inf")
            prauc_for_sort = prauc if np.isfinite(prauc) else -float("inf")
            ckpt_path = _save_checkpoint(model, save_dir, epoch)
            epoch_rows.append({
                "model": "fusion",
                "ablation": ablation,
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auc": val_metrics["vid_auc"],
                "val_ap": val_metrics["vid_prauc"],
                "val_balanced_accuracy": val_metrics["vid_bal_acc"],
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "checkpoint_saved": 1,
            })
            pd.DataFrame(epoch_rows, columns=EPOCH_METRIC_COLUMNS).to_csv(
                os.path.join(save_dir, "epoch_metrics.csv"),
                index=False,
                encoding="utf-8",
            )
            candidates.append(
                (bal_acc_for_sort, prauc_for_sort, epoch, ckpt_path)
            )
            candidates = sorted(
                candidates, key=lambda item: (item[0], item[1]), reverse=True
            )[:TOP_K_CKPT]

            if bal_acc_for_sort > best_monitor + MIN_DELTA:
                best_monitor = bal_acc_for_sort
                best_epoch = epoch
                early_stop_count = 0
            else:
                early_stop_count += 1

            print(
                f"    Inner Ep {epoch:03d} | Loss={train_loss:.4f} | "
                f"ValAcc={val_metrics['vid_acc']:.4f} | "
                f"BalAcc={bal_acc_for_sort:.4f} | PRAUC={prauc_for_sort:.4f}"
            )
            log_file.write(
                f"Ep{epoch:03d} loss={train_loss:.6f} "
                f"val_acc={val_metrics['vid_acc']:.6f} "
                f"bal_acc={bal_acc_for_sort:.6f} "
                f"prauc={prauc_for_sort:.6f}\n"
            )

            if early_stop_count >= EARLY_STOP_PATIENCE:
                print(f"    Inner early-stop epoch {epoch}")
                break

    keep_paths = [item[3] for item in candidates]
    _remove_non_selected_checkpoints(save_dir, keep_paths)
    candidates = [item for item in candidates if os.path.exists(item[3])]
    if not candidates:
        raise RuntimeError(f"no valid checkpoint in {save_dir}")
    return candidates, best_epoch


@torch.no_grad()
def validation_loss_from_model(model, loader, loss_fn):
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    for frame_seq, stat_feat, label, _ in loader:
        logits = model(
            frame_seq.to(DEVICE),
            stat_feat.to(DEVICE),
        )
        batch_size = int(label.shape[0])
        loss_sum += float(loss_fn(logits, label.to(DEVICE)).cpu()) * batch_size
        sample_count += batch_size
    return loss_sum / max(sample_count, 1)


@torch.no_grad()
def ensemble_eval_from_model(model, loader, threshold=0.5, desc="eval"):
    model.eval()
    records = []
    for frame_seq, stat_feat, label, video_keys in tqdm(loader, desc=desc):
        frame_seq = frame_seq.to(DEVICE)
        stat_feat = stat_feat.to(DEVICE)
        logits = model(frame_seq, stat_feat)
        prob = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        labels = label.cpu().numpy()
        for pr, lb, key in zip(prob, labels, video_keys):
            records.append(
                {"video_key": key, "label": int(lb), "prob": float(pr)}
            )
    _, df_video = build_video_df(records)
    return calc_video_metrics(df_video, threshold), df_video


@torch.no_grad()
def ensemble_eval_loaded_models(models, loader, threshold=0.5, desc="offline_eval"):
    """使用已加载 bundle 中的多个模型进行离线视频级评估。"""
    records = []
    for frame_seq, stat_feat, label, video_keys in tqdm(loader, desc=desc):
        frame_seq = frame_seq.to(DEVICE)
        stat_feat = stat_feat.to(DEVICE)
        logits = [model(frame_seq, stat_feat) for model in models]
        logits_avg = torch.stack(logits, dim=0).mean(dim=0)
        prob = F.softmax(logits_avg, dim=-1)[:, 1].cpu().numpy()
        labels = label.cpu().numpy()
        for pr, lb, key in zip(prob, labels, video_keys):
            records.append(
                {"video_key": key, "label": int(lb), "prob": float(pr)}
            )
    _, df_video = build_video_df(records)
    df_video["pred"] = (
        df_video["agg_prob"] >= float(threshold)
    ).astype(int)
    return calc_video_metrics(df_video, threshold), df_video


def evaluate_saved_model_bundle(bundle_path, root_dir=ROOT_DIR):
    """用保存的 bundle 对对应 outer-test 视频重新推理。"""
    models, bundle = load_final_model_bundle(bundle_path)
    all_samples = collect_samples(root_dir)
    test_keys = set(bundle["test_video_keys"])
    test_samples = [
        sample for sample in all_samples
        if str(sample["video_key"]) in test_keys
    ]
    if not test_samples:
        raise ValueError(f"no test samples found for bundle: {bundle_path}")

    test_ds = EventDataset(
        test_samples,
        is_train=False,
        stat_mean=bundle["stat_mean"],
        stat_std=bundle["stat_std"],
    )
    test_loader = make_loader(
        test_ds,
        BATCH_SIZE,
        seed=RANDOM_SEED + int(bundle["outer_fold"]) * 500,
    )
    return ensemble_eval_loaded_models(
        models,
        test_loader,
        threshold=float(bundle["threshold"]),
        desc=f"offline_test_fold_{bundle['outer_fold']}",
    )


def train_final_model(
    train_samples,
    stat_mean,
    stat_std,
    epochs,
    save_dir,
    seed,
    ablation="full",
):
    """Train on all outer-train samples with a fixed epoch count.

    The epoch count comes from inner CV. No outer-train subset is used for
    checkpoint selection in this phase; the last TOP_K checkpoints are used.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be positive, got {epochs}")

    os.makedirs(save_dir, exist_ok=True)
    for filename in os.listdir(save_dir):
        path = os.path.join(save_dir, filename)
        if filename.endswith(".pth") and os.path.isfile(path):
            os.unlink(path)

    seed_everything(seed)
    train_ds = EventDataset(train_samples, True, stat_mean, stat_std)
    sampler = VideoBalanceSampler(
        train_samples,
        max_seg_per_video=MAX_SEG_PER_VIDEO,
        rng_seed=seed,
    )
    train_loader = make_loader(train_ds, BATCH_SIZE, seed, sampler=sampler)
    model = EventFusionNet(ablation=ablation).to(DEVICE)
    loss_fn = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = make_warmup_cosine_scheduler(optimizer, epochs)

    saved = []
    first_saved_epoch = max(1, epochs - TOP_K_CKPT + 1)
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        scheduler.step()
        if epoch >= first_saved_epoch:
            path = _save_checkpoint(model, save_dir, epoch)
            saved.append((0.0, 0.0, epoch, path))
        print(f"    Final Ep {epoch:03d} | Loss={train_loss:.4f}")

    if not saved:
        raise RuntimeError(f"no final checkpoint in {save_dir}")
    return saved


# ============================================================
# Main nested CV
# ============================================================
def run_nested_cv(ablation):
    if ablation not in ABLATION_MODES:
        raise ValueError(f"unknown ablation mode: {ablation}")
    output_root = os.path.join(SAVE_ROOT, ablation)
    os.makedirs(output_root, exist_ok=True)
    seed_everything(RANDOM_SEED)

    all_samples = collect_samples(ROOT_DIR)
    if not all_samples:
        raise FileNotFoundError(f"No valid CSV samples under {ROOT_DIR}")

    df_all = pd.DataFrame(all_samples)
    df_video_table = build_video_table(df_all)
    print(f"Total segments: {len(df_all)}, total videos: {len(df_video_table)}")
    print(
        f"Class-0: {(df_video_table['label'] == 0).sum()}, "
        f"Class-1: {(df_video_table['label'] == 1).sum()}"
    )

    class_counts = df_video_table["label"].value_counts()
    if len(class_counts) < 2:
        raise ValueError("need both class 0 and class 1")
    if int(class_counts.min()) < N_FOLD:
        raise ValueError(
            f"min class count {int(class_counts.min())} < N_FOLD {N_FOLD}"
        )
    save_split_manifest(
        df_video_table,
        os.path.join(output_root, "split_manifest.csv"),
    )

    outer_cv = StratifiedGroupKFold(
        n_splits=N_FOLD,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    fold_summary = []
    all_outer_test_pred = []

    split_iter = outer_cv.split(
        df_video_table,
        y=df_video_table["label"],
        groups=df_video_table["video_key"],
    )
    for outer_fold_idx, (outer_tr_idx, outer_te_idx) in enumerate(split_iter, start=1):
        print("\n" + "=" * 70)
        print(f"==== {ablation} | Outer Fold {outer_fold_idx}/{N_FOLD} ====")
        outer_fold_dir = os.path.join(output_root, f"outer_fold_{outer_fold_idx}")
        os.makedirs(outer_fold_dir, exist_ok=True)

        outer_tr_keys = df_video_table.iloc[outer_tr_idx]["video_key"].tolist()
        outer_te_keys = df_video_table.iloc[outer_te_idx]["video_key"].tolist()
        df_outer_tr = rows_by_video_keys(df_all, outer_tr_keys)
        df_outer_te = rows_by_video_keys(df_all, outer_te_keys)
        df_outer_tr_video = build_video_table(df_outer_tr)

        inner_class_counts = df_outer_tr_video["label"].value_counts()
        actual_inner_split = min(INNER_N_FOLD, int(inner_class_counts.min()))
        if actual_inner_split < 2:
            raise RuntimeError(
                f"outer fold {outer_fold_idx}: inner split would be < 2"
            )

        inner_cv = StratifiedGroupKFold(
            n_splits=actual_inner_split,
            shuffle=True,
            random_state=RANDOM_SEED + outer_fold_idx * 100,
        )
        inner_oof_video_parts = []
        selected_epochs = []

        inner_iter = inner_cv.split(
            df_outer_tr_video,
            y=df_outer_tr_video["label"],
            groups=df_outer_tr_video["video_key"],
        )
        for inner_fold_idx, (inner_tr_idx, inner_val_idx) in enumerate(
            inner_iter, start=1
        ):
            print(
                f"\n---- OuterFold {outer_fold_idx} | "
                f"InnerFold {inner_fold_idx}/{actual_inner_split} ----"
            )
            inner_tr_keys = df_outer_tr_video.iloc[inner_tr_idx]["video_key"].tolist()
            inner_val_keys = df_outer_tr_video.iloc[inner_val_idx]["video_key"].tolist()
            df_inner_tr = rows_by_video_keys(df_outer_tr, inner_tr_keys)
            df_inner_val = rows_by_video_keys(df_outer_tr, inner_val_keys)

            assert set(df_inner_tr["video_key"]).isdisjoint(
                set(df_inner_val["video_key"])
            )
            assert set(df_inner_tr["video_key"]).isdisjoint(
                set(df_outer_te["video_key"])
            )
            assert set(df_inner_val["video_key"]).isdisjoint(
                set(df_outer_te["video_key"])
            )

            inner_tr_samples = df_inner_tr.to_dict("records")
            inner_val_samples = df_inner_val.to_dict("records")
            inner_stat_mean, inner_stat_std = compute_stat_scaler(inner_tr_samples)
            inner_dir = os.path.join(
                outer_fold_dir, f"inner_fold_{inner_fold_idx}"
            )
            ckpts, best_epoch = train_with_validation(
                train_samples=inner_tr_samples,
                val_samples=inner_val_samples,
                stat_mean=inner_stat_mean,
                stat_std=inner_stat_std,
                save_dir=inner_dir,
                seed_offset=outer_fold_idx * 1000 + inner_fold_idx * 10,
                ablation=ablation,
                outer_fold=outer_fold_idx,
                inner_fold=inner_fold_idx,
            )
            selected_epochs.append(best_epoch)

            val_ds = EventDataset(
                inner_val_samples,
                is_train=False,
                stat_mean=inner_stat_mean,
                stat_std=inner_stat_std,
            )
            val_loader = make_loader(
                val_ds,
                BATCH_SIZE,
                seed=RANDOM_SEED + outer_fold_idx * 100 + inner_fold_idx,
            )
            _, inner_val_video = ensemble_eval(
                EventFusionNet,
                ckpts,
                val_loader,
                threshold=0.5,
                ablation=ablation,
            )
            inner_oof_video_parts.append(inner_val_video)

        inner_oof_video = pd.concat(
            inner_oof_video_parts, ignore_index=True
        )
        if inner_oof_video["video_key"].duplicated().any():
            raise AssertionError("duplicate inner OOF video")

        fold_best_thr, selection_metrics = search_best_threshold(inner_oof_video)
        final_epochs = max(1, int(round(float(np.median(selected_epochs)))))
        inner_oof_video["model"] = "fusion"
        inner_oof_video["ablation"] = ablation
        inner_oof_video["animal_id"] = (
            inner_oof_video["video_key"].astype(str)
        )
        inner_oof_video["probability"] = inner_oof_video["agg_prob"]
        inner_oof_video["prediction"] = (
            inner_oof_video["agg_prob"] >= fold_best_thr
        ).astype(np.int64)
        inner_oof_video["pred"] = inner_oof_video["prediction"]
        inner_oof_video["outer_fold"] = outer_fold_idx
        inner_oof_video["fold_threshold"] = fold_best_thr
        inner_oof_video["threshold_objective"] = THRESHOLD_OBJECTIVE
        inner_oof_video.to_csv(
            os.path.join(outer_fold_dir, "inner_oof_video_pred.csv"),
            index=False,
            encoding="utf-8",
        )

        print(
            f"\nOuterFold {outer_fold_idx} selection | "
            f"epochs={final_epochs} threshold={fold_best_thr:.3f} | "
            f"OOF BalAcc={selection_metrics['selection_bal_acc']:.4f}"
        )

        # Final training uses every outer-train sample and a fixed epoch count
        # selected from inner CV. There is no outer-train validation loader.
        outer_train_samples = df_outer_tr.to_dict("records")
        outer_stat_mean, outer_stat_std = compute_stat_scaler(outer_train_samples)
        final_dir = os.path.join(outer_fold_dir, "outer_final_train")
        final_ckpts = train_final_model(
            train_samples=outer_train_samples,
            stat_mean=outer_stat_mean,
            stat_std=outer_stat_std,
            epochs=final_epochs,
            save_dir=final_dir,
            seed=RANDOM_SEED + outer_fold_idx * 2000,
            ablation=ablation,
        )
        final_bundle_path = save_final_model_bundle(
            final_ckpts=final_ckpts,
            save_dir=final_dir,
            ablation=ablation,
            stat_mean=outer_stat_mean,
            stat_std=outer_stat_std,
            threshold=fold_best_thr,
            final_epochs=final_epochs,
            outer_fold_idx=outer_fold_idx,
            seed=RANDOM_SEED + outer_fold_idx * 2000,
            test_video_keys=outer_te_keys,
        )

        outer_test_samples = df_outer_te.to_dict("records")
        outer_test_ds = EventDataset(
            outer_test_samples,
            is_train=False,
            stat_mean=outer_stat_mean,
            stat_std=outer_stat_std,
        )
        outer_test_loader = make_loader(
            outer_test_ds,
            BATCH_SIZE,
            seed=RANDOM_SEED + outer_fold_idx * 500,
        )
        test_metrics, df_test_video = ensemble_eval(
            EventFusionNet,
            final_ckpts,
            outer_test_loader,
            threshold=fold_best_thr,
            ablation=ablation,
        )
        df_test_video["model"] = "fusion"
        df_test_video["ablation"] = ablation
        df_test_video["animal_id"] = (
            df_test_video["video_key"].astype(str)
        )
        df_test_video["probability"] = df_test_video["agg_prob"]
        df_test_video["outer_fold"] = outer_fold_idx
        df_test_video["fold_threshold"] = fold_best_thr
        df_test_video["threshold_objective"] = THRESHOLD_OBJECTIVE
        df_test_video["pred"] = (
            df_test_video["agg_prob"] >= fold_best_thr
        ).astype(int)
        df_test_video["prediction"] = df_test_video["pred"]
        df_test_video["checkpoint_id"] = os.path.relpath(
            final_bundle_path,
            SAVE_ROOT,
        )
        all_outer_test_pred.append(df_test_video)
        df_test_video.to_csv(
            os.path.join(outer_fold_dir, "outer_test_vid_pred.csv"),
            index=False,
            encoding="utf-8",
        )

        print(
            f"Outer-Test | Acc={test_metrics['vid_acc']:.4f} "
            f"AUC={test_metrics['vid_auc']:.4f} "
            f"PRAUC={test_metrics['vid_prauc']:.4f} "
            f"F1={test_metrics['vid_f1']:.4f} "
            f"BalAcc={test_metrics['vid_bal_acc']:.4f} "
            f"Sens={test_metrics['vid_sensitivity']:.4f} "
            f"Spec={test_metrics['vid_specificity']:.4f}"
        )

        fold_summary.append(
            {
                "outer_fold": outer_fold_idx,
                "final_epochs": final_epochs,
                "threshold": fold_best_thr,
                "selection_acc": selection_metrics["selection_acc"],
                "selection_f1": selection_metrics["selection_f1"],
                "selection_bal_acc": selection_metrics["selection_bal_acc"],
                "test_acc": test_metrics["vid_acc"],
                "test_auc": test_metrics["vid_auc"],
                "test_prauc": test_metrics["vid_prauc"],
                "test_f1": test_metrics["vid_f1"],
                "test_bal_acc": test_metrics["vid_bal_acc"],
                "test_sensitivity": test_metrics["vid_sensitivity"],
                "test_specificity": test_metrics["vid_specificity"],
                "n_test_videos": len(outer_te_keys),
                "model_bundle": os.path.relpath(final_bundle_path, output_root),
            }
        )

    df_summary = pd.DataFrame(fold_summary)
    df_summary.to_csv(
        os.path.join(output_root, "outer_5fold_summary.csv"),
        index=False,
        encoding="utf-8",
    )
    save_run_manifest(df_summary, output_root, ablation)

    df_all_test_video = pd.concat(all_outer_test_pred, ignore_index=True)
    if df_all_test_video["video_key"].duplicated().any():
        raise AssertionError("duplicate outer-test video")
    df_all_test_video.to_csv(
        os.path.join(output_root, "all_outer_test_vid_pred.csv"),
        index=False,
        encoding="utf-8",
    )
    df_all_test_video[PREDICTION_COLUMNS].to_csv(
        os.path.join(output_root, "standardized_predictions.csv"),
        index=False,
        encoding="utf-8",
    )

    pooled = calc_pooled_test_metrics(df_all_test_video)
    pd.DataFrame([pooled]).to_csv(
        os.path.join(output_root, "pooled_outer_test_metrics.csv"),
        index=False,
        encoding="utf-8",
    )

    bootstrap_ci = bootstrap_cluster_ci(
        df_all_test_video,
        n_bootstrap=BOOTSTRAP_REPS,
        seed=RANDOM_SEED + 9000,
    )
    bootstrap_ci.to_csv(
        os.path.join(output_root, "pooled_outer_test_bootstrap_ci.csv"),
        index=False,
        encoding="utf-8",
    )

    calibration = calc_calibration_metrics(
        df_all_test_video,
        n_bins=CALIBRATION_BINS,
    )
    pd.DataFrame([calibration]).to_csv(
        os.path.join(output_root, "pooled_outer_test_calibration.csv"),
        index=False,
        encoding="utf-8",
    )
    calibration_curve = build_calibration_curve(
        df_all_test_video,
        n_bins=CALIBRATION_BINS,
    )
    calibration_curve.to_csv(
        os.path.join(output_root, "pooled_outer_test_calibration_curve.csv"),
        index=False,
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print(df_summary.to_string(index=False))
    print("\n==== Outer-Test Mean ± Std ====")
    metric_list = [
        "test_acc",
        "test_auc",
        "test_prauc",
        "test_f1",
        "test_bal_acc",
        "test_sensitivity",
        "test_specificity",
    ]
    for metric in metric_list:
        values = df_summary[metric].dropna().values
        if len(values) == 0:
            print(f"{metric:22s}: NaN")
        elif len(values) == 1:
            print(f"{metric:22s}: {values[0]:.4f} ± NaN")
        else:
            print(
                f"{metric:22s}: {np.mean(values):.4f} ± "
                f"{np.std(values, ddof=1):.4f}"
            )

    print("\n==== Pooled Outer-Test ====")
    print(
        f"{ablation} | videos={pooled['n_videos']} | "
        f"ACC={pooled['acc']:.4f} | "
        f"AUC={pooled['auc']:.4f} | "
        f"PRAUC={pooled['prauc']:.4f} | "
        f"F1={pooled['f1']:.4f} | "
        f"Sens={pooled['sensitivity']:.4f} | "
        f"Spec={pooled['specificity']:.4f}"
    )
    print("\n==== Pooled Outer-Test Calibration ====")
    print(
        f"Brier={calibration['brier']:.4f} | "
        f"ECE={calibration['ece']:.4f} | "
        f"MCE={calibration['mce']:.4f} | "
        f"Intercept={calibration['calibration_intercept']:.4f} | "
        f"Slope={calibration['calibration_slope']:.4f}"
    )
    return df_summary, pooled, bootstrap_ci, calibration, df_all_test_video


def main():
    global RUN_START_TIME
    RUN_START_TIME = datetime.now().isoformat(timespec="seconds")
    os.makedirs(SAVE_ROOT, exist_ok=True)
    os.makedirs(os.path.join(SAVE_ROOT, "logs"), exist_ok=True)
    prepare_run_metadata()
    pd.DataFrame(columns=RUN_MANIFEST_COLUMNS).to_csv(
        os.path.join(SAVE_ROOT, "logs", "run_manifest.csv"),
        index=False,
        encoding="utf-8",
    )
    all_summaries = []
    pooled_rows = []
    bootstrap_rows = []
    calibration_rows = []
    prediction_frames = []
    for ablation in ABLATION_MODES:
        print("\n" + "#" * 80)
        print(f"######## Starting ablation: {ablation} ########")
        summary, pooled, bootstrap_ci, calibration, predictions = run_nested_cv(
            ablation
        )
        summary = summary.copy()
        summary.insert(0, "ablation", ablation)
        all_summaries.append(summary)
        pooled_rows.append({"ablation": ablation, **pooled})
        bootstrap_ci = bootstrap_ci.copy()
        bootstrap_ci.insert(0, "ablation", ablation)
        bootstrap_rows.append(bootstrap_ci)
        calibration_rows.append({"ablation": ablation, **calibration})
        prediction_frames.append(predictions.assign(ablation=ablation))

    pd.concat(all_summaries, ignore_index=True).to_csv(
        os.path.join(SAVE_ROOT, "ablation_outer_5fold_summary.csv"),
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame(pooled_rows).to_csv(
        os.path.join(SAVE_ROOT, "ablation_pooled_outer_test_metrics.csv"),
        index=False,
        encoding="utf-8",
    )
    pd.concat(bootstrap_rows, ignore_index=True).to_csv(
        os.path.join(SAVE_ROOT, "ablation_pooled_outer_test_bootstrap_ci.csv"),
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame(calibration_rows).to_csv(
        os.path.join(SAVE_ROOT, "ablation_pooled_outer_test_calibration.csv"),
        index=False,
        encoding="utf-8",
    )

    save_paper_tables(
        all_summaries=all_summaries,
        pooled_rows=pooled_rows,
        bootstrap_rows=bootstrap_rows,
        calibration_rows=calibration_rows,
    )
    save_auc_pr_curves(prediction_frames)
    pd.concat(prediction_frames, ignore_index=True)[PREDICTION_COLUMNS].to_csv(
        os.path.join(SAVE_ROOT, "standardized_predictions.csv"),
        index=False,
        encoding="utf-8",
    )
    consolidate_epoch_metrics()


def calc_pooled_test_metrics(df_test):
    y_true = df_test["label"].to_numpy()
    y_prob = df_test["agg_prob"].to_numpy()
    y_pred = df_test["prediction"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return {
        "acc": float(np.mean(y_pred == y_true)),
        "auc": safe_roc_auc(y_true, y_prob),
        "prauc": safe_ap(y_true, y_prob),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "n_videos": int(len(df_test)),
    }


def _classification_metric_values(y_true, y_prob, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return {
        "acc": float(np.mean(y_pred == y_true)),
        "auc": safe_roc_auc(y_true, y_prob),
        "prauc": safe_ap(y_true, y_prob),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
    }


def build_calibration_curve(df_video, n_bins=10):
    y_true = df_video["label"].to_numpy(dtype=np.int64)
    y_prob = np.clip(df_video["agg_prob"].to_numpy(dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bin_edges[1:-1], right=False)
    rows = []
    for bin_idx in range(n_bins):
        mask = bin_ids == bin_idx
        if not np.any(mask):
            rows.append(
                {
                    "bin": bin_idx,
                    "bin_lower": bin_edges[bin_idx],
                    "bin_upper": bin_edges[bin_idx + 1],
                    "n_videos": 0,
                    "mean_predicted_prob": np.nan,
                    "fraction_positive": np.nan,
                    "absolute_gap": np.nan,
                }
            )
            continue
        mean_prob = float(np.mean(y_prob[mask]))
        fraction_positive = float(np.mean(y_true[mask]))
        rows.append(
            {
                "bin": bin_idx,
                "bin_lower": bin_edges[bin_idx],
                "bin_upper": bin_edges[bin_idx + 1],
                "n_videos": int(np.sum(mask)),
                "mean_predicted_prob": mean_prob,
                "fraction_positive": fraction_positive,
                "absolute_gap": abs(mean_prob - fraction_positive),
            }
        )
    return pd.DataFrame(rows)


def calc_calibration_metrics(df_video, n_bins=10):
    y_true = df_video["label"].to_numpy(dtype=np.int64)
    y_prob = np.clip(df_video["agg_prob"].to_numpy(dtype=np.float64), 0.0, 1.0)
    curve = build_calibration_curve(df_video, n_bins=n_bins)
    counts = curve["n_videos"].to_numpy(dtype=np.float64)
    gaps = curve["absolute_gap"].fillna(0.0).to_numpy(dtype=np.float64)
    total = max(float(np.sum(counts)), 1.0)

    result = {
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": float(np.sum(counts * gaps) / total),
        "mce": float(np.max(gaps)) if len(gaps) else np.nan,
        "n_videos": int(len(df_video)),
    }

    if len(np.unique(y_true)) < 2:
        result["calibration_intercept"] = np.nan
        result["calibration_slope"] = np.nan
        return result

    clipped_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    logit_prob = np.log(clipped_prob / (1.0 - clipped_prob)).reshape(-1, 1)
    try:
        calibration_model = LogisticRegression(
            C=1e6,
            solver="lbfgs",
            max_iter=1000,
        )
        calibration_model.fit(logit_prob, y_true)
        result["calibration_intercept"] = float(
            calibration_model.intercept_[0]
        )
        result["calibration_slope"] = float(calibration_model.coef_[0, 0])
    except Exception:
        result["calibration_intercept"] = np.nan
        result["calibration_slope"] = np.nan
    return result


def bootstrap_cluster_ci(df_video, n_bootstrap=2000, seed=42, alpha=0.05):
    """Bootstrap pooled metrics by original video, i.e. one video per patient."""
    if df_video["video_key"].duplicated().any():
        raise ValueError("bootstrap input must contain one row per video_key")
    if len(df_video) == 0:
        raise ValueError("bootstrap input is empty")

    y_true = df_video["label"].to_numpy(dtype=np.int64)
    y_prob = np.clip(df_video["agg_prob"].to_numpy(dtype=np.float64), 0.0, 1.0)
    y_pred = df_video["prediction"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    metric_names = [
        "acc",
        "auc",
        "prauc",
        "f1",
        "bal_acc",
        "sensitivity",
        "specificity",
        "brier",
        "ece",
        "mce",
        "calibration_intercept",
        "calibration_slope",
    ]
    values = {name: [] for name in metric_names}

    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, len(df_video), size=len(df_video))
        sample_df = pd.DataFrame(
            {
                "video_key": np.arange(len(sample_idx)),
                "label": y_true[sample_idx],
                "agg_prob": y_prob[sample_idx],
                "prediction": y_pred[sample_idx],
            }
        )
        classification = _classification_metric_values(
            sample_df["label"].to_numpy(),
            sample_df["agg_prob"].to_numpy(),
            sample_df["prediction"].to_numpy(),
        )
        calibration = calc_calibration_metrics(sample_df, n_bins=CALIBRATION_BINS)
        combined = {**classification, **calibration}
        for name in metric_names:
            values[name].append(combined.get(name, np.nan))

    point_classification = _classification_metric_values(y_true, y_prob, y_pred)
    point_calibration = calc_calibration_metrics(
        df_video,
        n_bins=CALIBRATION_BINS,
    )
    point = {**point_classification, **point_calibration}
    rows = []
    lower_q = 100.0 * alpha / 2.0
    upper_q = 100.0 * (1.0 - alpha / 2.0)
    for name in metric_names:
        arr = np.asarray(values[name], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        rows.append(
            {
                "metric": name,
                "estimate": float(point.get(name, np.nan)),
                "ci_lower": float(np.percentile(arr, lower_q)) if len(arr) else np.nan,
                "ci_upper": float(np.percentile(arr, upper_q)) if len(arr) else np.nan,
                "n_valid_bootstrap": int(len(arr)),
                "n_bootstrap": int(n_bootstrap),
                "cluster_unit": "video_key (one video = one patient)",
            }
        )
    return pd.DataFrame(rows)


def save_paper_tables(
    all_summaries,
    pooled_rows,
    bootstrap_rows,
    calibration_rows,
):
    """Save numeric and LaTeX summaries suitable for manuscript tables."""
    fold_results = pd.concat(all_summaries, ignore_index=True)
    fold_metrics = [
        "test_acc",
        "test_auc",
        "test_prauc",
        "test_f1",
        "test_bal_acc",
        "test_sensitivity",
        "test_specificity",
    ]
    fold_long = []
    for ablation, group in fold_results.groupby("ablation", sort=False):
        for metric in fold_metrics:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            fold_long.append(
                {
                    "ablation": ablation,
                    "metric": metric,
                    "n_folds": int(len(values)),
                    "mean": float(np.mean(values)) if len(values) else np.nan,
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                    "mean_pm_std": (
                        f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}"
                        if len(values) > 1
                        else (f"{values[0]:.4f} ± NaN" if len(values) else "NaN")
                    ),
                }
            )
    fold_long_df = pd.DataFrame(fold_long)
    fold_long_df.to_csv(
        os.path.join(SAVE_ROOT, "paper_outer_test_mean_std_long.csv"),
        index=False,
        encoding="utf-8",
    )
    fold_table = fold_long_df.pivot(
        index="ablation", columns="metric", values="mean_pm_std"
    ).reset_index()
    fold_table.to_csv(
        os.path.join(SAVE_ROOT, "paper_table_outer_test_mean_std.csv"),
        index=False,
        encoding="utf-8",
    )
    fold_table.to_latex(
        os.path.join(SAVE_ROOT, "paper_table_outer_test_mean_std.tex"),
        index=False,
        escape=True,
    )

    pooled_df = pd.DataFrame(pooled_rows)
    bootstrap_df = pd.concat(bootstrap_rows, ignore_index=True)
    calibration_df = pd.DataFrame(calibration_rows)
    pooled_table = pooled_df.copy()
    for metric in ["acc", "auc", "prauc", "f1", "sensitivity", "specificity"]:
        ci = bootstrap_df[bootstrap_df["metric"] == metric].set_index("ablation")
        pooled_table[f"{metric}_estimate"] = pooled_table[metric]
        pooled_table[f"{metric}_95ci"] = pooled_table["ablation"].map(
            ci.apply(
                lambda row: (
                    f"{row['estimate']:.4f} "
                    f"({row['ci_lower']:.4f}, {row['ci_upper']:.4f})"
                ),
                axis=1,
            )
        )
    for metric in ["brier", "ece", "mce", "calibration_intercept", "calibration_slope"]:
        pooled_table[f"{metric}"] = calibration_df.set_index("ablation").loc[
            pooled_table["ablation"], metric
        ].to_numpy()
        ci = bootstrap_df[bootstrap_df["metric"] == metric].set_index("ablation")
        pooled_table[f"{metric}_95ci"] = pooled_table["ablation"].map(
            ci.apply(
                lambda row: (
                    f"{row['estimate']:.4f} "
                    f"({row['ci_lower']:.4f}, {row['ci_upper']:.4f})"
                ),
                axis=1,
            )
        )

    pooled_table.to_csv(
        os.path.join(SAVE_ROOT, "paper_table_pooled_outer_test_ci.csv"),
        index=False,
        encoding="utf-8",
    )
    pooled_table.to_latex(
        os.path.join(SAVE_ROOT, "paper_table_pooled_outer_test_ci.tex"),
        index=False,
        escape=True,
    )


def save_auc_pr_curves(prediction_frames):
    """Save pooled video-level ROC and PR curves for all ablation models."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib; install it before running the experiments."
        ) from exc

    plot_root = os.path.join(SAVE_ROOT, "paper_auc_pr_curves")
    os.makedirs(plot_root, exist_ok=True)
    colors = {
        "full": "#1f77b4",
        "wo_frame": "#d62728",
        "wo_point": "#2ca02c",
        "wo_stat": "#9467bd",
    }
    curve_rows = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for predictions in prediction_frames:
        ablation = str(predictions["ablation"].iloc[0])
        y_true = predictions["label"].to_numpy(dtype=np.int64)
        y_prob = np.clip(
            predictions["agg_prob"].to_numpy(dtype=np.float64), 0.0, 1.0
        )
        if len(np.unique(y_true)) < 2:
            print(f"[WARN] skip ROC/PR curve for {ablation}: only one class")
            continue

        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
        roc_auc = float(roc_auc_score(y_true, y_prob))
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)
        pr_auc = float(average_precision_score(y_true, y_prob))

        roc_df = pd.DataFrame(
            {
                "fpr": fpr,
                "tpr": tpr,
                "threshold": roc_thresholds,
            }
        )
        roc_df.to_csv(
            os.path.join(plot_root, f"{ablation}_roc_curve.csv"),
            index=False,
            encoding="utf-8",
        )
        pr_df = pd.DataFrame(
            {
                "recall": recall,
                "precision": precision,
                "threshold": np.append(pr_thresholds, np.nan),
            }
        )
        pr_df.to_csv(
            os.path.join(plot_root, f"{ablation}_pr_curve.csv"),
            index=False,
            encoding="utf-8",
        )
        curve_rows.extend(
            [{"ablation": ablation, "curve": "ROC", **row} for row in roc_df.to_dict("records")]
        )
        curve_rows.extend(
            [{"ablation": ablation, "curve": "PR", **row} for row in pr_df.to_dict("records")]
        )

        color = colors.get(ablation)
        axes[0].plot(
            fpr,
            tpr,
            linewidth=2,
            color=color,
            label=f"{ablation} (AUC={roc_auc:.3f})",
        )
        axes[1].plot(
            recall,
            precision,
            linewidth=2,
            color=color,
            label=f"{ablation} (AP={pr_auc:.3f})",
        )

    axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    axes[0].set_title("Video-level ROC curve")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(alpha=0.25)

    prevalence = np.nan
    if prediction_frames:
        all_labels = pd.concat(prediction_frames, ignore_index=True)["label"]
        prevalence = float(all_labels.mean())
    if np.isfinite(prevalence):
        axes[1].axhline(
            prevalence,
            linestyle="--",
            color="gray",
            linewidth=1,
            label=f"prevalence={prevalence:.3f}",
        )
    axes[1].set_title("Video-level precision-recall curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="lower left", fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.savefig(
        os.path.join(plot_root, "ablation_roc_pr_curves.png"),
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(plot_root, "ablation_roc_pr_curves.pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)

    pd.DataFrame(curve_rows).to_csv(
        os.path.join(plot_root, "ablation_roc_pr_curves.csv"),
        index=False,
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
