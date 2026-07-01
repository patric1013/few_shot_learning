# DINOv2 Few-Shot Screw Recognition

这个项目使用冻结的 DINOv2 编码器提取螺丝头图像特征，训练一个小型 SupCon 投影头把同型号样本拉近、不同型号样本拉远，最后用类别 prototype 做闭集识别。

## 环境

```bash
uv venv --python python3.10 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

当前系统 Python 3.14 不建议用于 PyTorch；本项目配置为 Python 3.10-3.12。

## 训练

```bash
python train.py --data_dir dataset --model dinov2_vits14 --out_dir artifacts
```

默认会：

- 按子文件夹名读取型号标签；
- 先跑冻结 DINOv2 原始 embedding 的 leave-one-out prototype baseline；
- 训练冻结 DINOv2 + 投影头的 SupCon embedding；
- 保存 `projector.pt`, `label_map.json`, `prototypes.npy`, `config.yaml`, `metrics.json`；
- 输出 confusion matrix 和 embedding 可视化图。

如果显存和时间允许，可以试：

```bash
python train.py --data_dir dataset --model dinov2_vitb14 --out_dir artifacts_vitb
```

## 预测

```bash
python predict.py --image dataset/NAS8804_7/capture_20260608_132412_497_glm.jpg --artifacts artifacts
```

输出示例：

```json
{"label": "NAS8804_7", "score": 0.87, "topk": [["NAS8804_7", 0.87]]}
```

## 评估

```bash
python evaluate.py --data_dir dataset --artifacts artifacts
python compare_backbones.py --data_dir dataset --models dinov2_vits14 dinov2_vitb14
python cross_validate.py --data_dir dataset --out_dir artifacts_5fold
python min_train_size.py --data_dir dataset --out_dir artifacts_min_train_size
```

`evaluate.py` 会重新计算原始 DINOv2 baseline 和训练后投影 embedding 的 leave-one-out prototype 指标。
`cross_validate.py` 会做 5 折分层交叉验证；每一折只用训练折训练投影头和 prototype，测试折完全不参与训练。
`min_train_size.py` 会按每类训练图数量递增测试，剩余图片全部作为验证集，寻找达到目标准确率的最小训练集。
