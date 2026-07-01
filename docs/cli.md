# CLI Usage

本项目采用 `src/` layout，正式命令入口来自 `pyproject.toml` 的 `[project.scripts]`。开发前建议先安装 editable package：

```bash
uv venv --python python3.10 .venv
source .venv/bin/activate
uv pip install -e ".[dev,dvc,tracking]"
```

最小开发安装：

```bash
uv pip install -e ".[dev]"
```

## Console Scripts

```bash
screw-train --data_dir data/raw/dataset --model dinov2_vits14 --out_dir runs/train
screw-predict --image data/raw/dataset/NAS8804_7/capture_20260608_132412_497_glm.jpg --artifacts runs/train
screw-evaluate --data_dir data/raw/dataset --artifacts runs/train
screw-compare-backbones --data_dir data/raw/dataset --models dinov2_vits14 dinov2_vitb14
screw-cross-validate --config configs/train_val_classifier.yaml
screw-unfreeze-sweep --config configs/train_val_classifier_vitb14_cls_arcface_unfreeze_sweep.yaml
screw-min-train-size --data_dir data/raw/dataset --out_dir runs/min_train_size
```

源码树调试时也可以直接运行包内模块：

```bash
python -m screw_fewshot.train_cli --help
python -m screw_fewshot.predict_cli --help
python -m screw_fewshot.evaluate_cli --help
python -m screw_fewshot.compare_backbones_cli --help
python -m screw_fewshot.cross_validate_cli --help
python -m screw_fewshot.unfreeze_sweep_cli --help
python -m screw_fewshot.min_train_size_cli --help
```

## YAML Experiments

```bash
screw-cross-validate --config configs/train_val_classifier.yaml
screw-cross-validate --config configs/cv_classifier.yaml --max_folds 1
screw-unfreeze-sweep --config configs/train_val_classifier_vitb14_cls_arcface_unfreeze_sweep.yaml
```

YAML 提供主配置，命令行参数作为 override。比如：

```bash
screw-cross-validate --config configs/train_val_classifier.yaml --batch_size 12 --lr 0.0005
```

## DVC and MLflow

DVC stage:

```bash
dvc repro train_val_classifier
dvc repro train_val_cls_arcface_unfreeze_sweep
```

本地 MLflow tracking:

```bash
MLFLOW_TRACKING_URI=file:./mlruns screw-cross-validate --config configs/train_val_classifier.yaml
MLFLOW_TRACKING_URI=file:./mlruns screw-unfreeze-sweep --config configs/train_val_classifier_vitb14_cls_arcface_unfreeze_sweep.yaml
mlflow ui --backend-store-uri ./mlruns
```
