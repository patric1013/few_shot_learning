# DINOv2 Few-Shot Screw Recognition

这个项目使用冻结的 DINOv2 编码器提取螺丝头图像特征，训练一个小型 SupCon 投影头把同型号样本拉近、不同型号样本拉远，最后用类别 prototype 做闭集识别。

## 环境

```bash
uv venv --python python3.10 .venv
source .venv/bin/activate
uv pip install -e ".[dev,dvc,tracking]"
```

如果只需要运行测试和基础 CLI，也可以安装最小开发依赖：

```bash
uv pip install -e ".[dev]"
```

当前系统 Python 3.14 不建议用于 PyTorch；本项目配置为 Python 3.10-3.12。命令行入口由 `pyproject.toml` 的 `screw-*` console scripts 提供，根目录不再保留 `train.py` 这类 wrapper。

## 训练

```bash
screw-train --data_dir data/raw/dataset --model dinov2_vits14 --out_dir runs/train
```

默认会：

- 按子文件夹名读取型号标签；
- 先跑冻结 DINOv2 原始 embedding 的 leave-one-out prototype baseline；
- 训练冻结 DINOv2 + 投影头的 SupCon embedding；
- 保存 `projector.pt`, `label_map.json`, `prototypes.npy`, `config.yaml`, `metrics.json`；
- 输出 confusion matrix 和 embedding 可视化图。

如果显存和时间允许，可以试：

```bash
screw-train --data_dir data/raw/dataset --model dinov2_vitb14 --out_dir runs/train_vitb
```

## 预测

```bash
screw-predict --image data/raw/dataset/NAS8804_7/capture_20260608_132412_497_glm.jpg --artifacts runs/train
```

输出示例：

```json
{"label": "NAS8804_7", "score": 0.87, "topk": [["NAS8804_7", 0.87]]}
```

## 评估

```bash
screw-evaluate --data_dir data/raw/dataset --artifacts runs/train
screw-compare-backbones --data_dir data/raw/dataset --models dinov2_vits14 dinov2_vitb14
screw-cross-validate --config configs/train_val_classifier.yaml
screw-unfreeze-sweep --config configs/train_val_classifier_vitb14_cls_arcface_unfreeze_sweep.yaml
screw-min-train-size --data_dir data/raw/dataset --out_dir runs/min_train_size
```

`screw-evaluate` 会重新计算原始 DINOv2 baseline 和训练后投影 embedding 的 leave-one-out prototype 指标。
`screw-cross-validate` 会做分层交叉验证或 train/val classifier 实验；每一折只用训练折训练模型，测试折完全不参与训练。
`screw-unfreeze-sweep` 会以 cls + ArcFace classifier 实验为基准，依次尝试多个 `unfreeze_last_layers`，并在启用 MLflow 时把每个层数作为独立 run 记录。
`screw-min-train-size` 会按每类训练图数量递增测试，剩余图片全部作为验证集，寻找达到目标准确率的最小训练集。

更多命令、YAML 配置、DVC 和 MLflow 示例见 [docs/cli.md](docs/cli.md)。
