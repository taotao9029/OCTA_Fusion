# RetinaFuse：Dual-Stream Neurovascular Fusion Network for OCTA Stroke Classification

[中文说明 / Chinese overview](#中文说明)

This repository implements a **Dual-Stream Neurovascular Fusion Network (DNF-Net)** for binary stroke classification from mouse fundus OCTA videos. The model combines an event-frame stream, which captures spatial-temporal vascular activity, with a statistical stream describing event dynamics. An adaptive softmax gate learns the contribution of each stream before classification.

## Architecture

`OCTA video → event stream + vascular filtering → event-frame encoder + statistical encoder → adaptive gated fusion → classification head`.

The frame branch uses 3-D convolutions and temporal Transformer encoding. The statistical branch extracts twelve interpretable event descriptors. The fusion gate produces normalized branch weights, enabling contribution analysis and controlled ablation (`full`, `wo_frame`, `wo_stat`).

## Installation

```bash
conda env create -f yaml/environment-fusion.yaml
conda activate fusion
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CUDA is recommended; CPU execution is supported for verification but is slower. Python 3.10 and the pinned versions in `yaml/environment-fusion.yaml` are recommended for reproducibility.

## Data requirements

Event CSV files must contain `timestamp(s)`, `x`, `y`, and `polarity`. The default layout is:

```text
output_filter_event/
├── 0/   # healthy
└── 1/   # stroke
```

The fixed five-fold split is read from `split_manifest.csv`. Keep `video_key` consistent across original and augmented views. Do not regenerate folds during evaluation.

## Reproducible workflow

```bash
python Video2Events.py       # convert videos to event streams
python seg.py                # generate vessel masks
python event_filter.py       # retain vessel-region events
python train_fusion.py       # nested five-fold training and ablations
python train_group_out.py    # leave-date-out external validation
python audit_outputs.py      # manifests, hashes and runtime report
```

Before training, verify `yaml/fusion.yaml`, especially data root, sequence length, image size, fold numbers, threshold objective, batch size, learning rate and epochs.

## Evaluation protocol

Outer-test videos are evaluated exactly once. Epochs and thresholds are selected only from inner validation/OOF predictions. `predictions_original_only.csv` uses original views only; `predictions_tta.csv` aggregates original and augmented views with the fixed original-only threshold. Report ROC-AUC, PR-AUC, accuracy, balanced accuracy, F1, sensitivity and specificity.

## Outputs

Each ablation directory under `output/` contains model bundles, `predictions_original_only.csv`, `predictions_tta.csv`, `sample_view_manifest.csv`, `run_manifest.json`, `resolved_config.yaml`, `runtime_report.json`, `checkpoint_sha256.csv`, and `requirements-lock.txt`. The sample manifest records `animal_id`, `source_video_id`, filepath, label, fold, view identity, augmentation type and seed. Gate weights and audit diagnostics are retained for interpretability.

## Group-out validation

Place the independent date grouping in `leave_date.csv`, then run `train_group_out.py`. The held-out date must not be used for model selection. Save its predictions, configuration hash, checkpoint hash, runtime report and Git commit together.

## Repository layout

`train_fusion.py` — nested five-fold training; `train_group_out.py` — date-based external validation; `audit_outputs.py` — audit export; `yaml/` — configuration and environment; `feature_out/` — features and split manifests; `output/` — checkpoints, predictions and reports.

## 中文说明

DNF-Net 是面向 OCTA 脑卒中分类的双流神经血管融合网络：帧分支提取时空血管活动，统计分支提取十二维事件动力学特征，随后通过自适应 Softmax 门控融合。项目支持固定嵌套五折、leave-date-out 外部验证、original-only/TTA 分离、门控权重分析和完整审计清单。安装、数据格式和运行命令以上方英文说明为准。

## Citation

When using this repository, cite the associated study and report the model version, split manifest, configuration hash and Git commit.

## Copyright

Copyright (c) 2025 Taotao9029. All rights reserved.
