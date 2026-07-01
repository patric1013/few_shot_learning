# Raw DINO 和 SupCon + Prototype 结构图

这个项目里实际对比的是两条路线:

```text
baseline_raw:
DINOv2 原始 embedding + prototype 分类

projected_supcon:
DINOv2 原始 embedding -> SupCon projector -> projected embedding + prototype 分类
```

它们最后都用 prototype 分类。真正的区别是:

```text
Raw DINO:
直接用 DINOv2 原始 embedding。

SupCon + Prototype:
先训练一个 projector, 把 DINOv2 embedding 变成更适合区分类别的 embedding。
```

## 1. Raw DINO + Prototype

这条路线不训练任何参数。

训练/建库阶段:

```mermaid
flowchart LR
    A[训练图片<br/>按型号文件夹标注] --> B[DINOv2 Encoder<br/>冻结, 不训练]
    B --> C[Raw DINO embedding<br/>384维]
    C --> D[按类别求平均]
    D --> E[Raw prototypes<br/>每个型号一个中心向量]
```

预测阶段:

```mermaid
flowchart LR
    A[新图片] --> B[DINOv2 Encoder<br/>冻结, 不训练]
    B --> C[Raw DINO embedding<br/>384维]
    D[Raw prototypes<br/>类别中心库] --> E[余弦相似度比较]
    C --> E
    E --> F[相似度最高的型号]
```

这就是 `baseline_raw`。它的含义是:

```text
不用训练 projector。
只相信 DINOv2 原本的视觉特征空间。
每个类别用 raw embedding 的平均值作为 prototype。
```

对应代码:

- 提取 raw embedding: `src/screw_fewshot/train_cli.py`
- prototype 计算: `src/screw_fewshot/metrics.py`
- raw 指标输出: `artifacts_retrained/metrics.json` 里的 `baseline_raw`

## 2. SupCon + Prototype

这条路线会训练一个 projector。

SupCon 训练阶段:

```mermaid
flowchart LR
    A[训练图片<br/>按型号文件夹标注] --> B[两路数据增强<br/>view A / view B]
    B --> C[DINOv2 Encoder<br/>冻结, 不训练]
    C --> D[Projector MLP<br/>训练这里的参数]
    D --> E[Projected embedding<br/>256维]
    E --> F[SupCon Loss<br/>同型号拉近<br/>不同型号推远]
    F --> D
```

训练完成后建库:

```mermaid
flowchart LR
    A[训练图片] --> B[DINOv2 Encoder<br/>冻结, 不训练]
    B --> C[Projector MLP<br/>已训练]
    C --> D[Projected embedding<br/>256维]
    D --> E[按类别求平均]
    E --> F[prototypes.npy<br/>每个型号一个中心向量]
    C --> G[projector.pt]
```

预测阶段:

```mermaid
flowchart LR
    A[新图片] --> B[DINOv2 Encoder<br/>冻结, 不训练]
    B --> C[Projector MLP<br/>已训练]
    C --> D[Projected embedding<br/>256维]
    E[prototypes.npy<br/>类别中心库] --> F[余弦相似度比较]
    D --> F
    F --> G[相似度最高的型号]
```

这就是 `projected_supcon`。它的含义是:

```text
DINOv2 还是冻结的。
只训练 projector。
SupCon 负责让同型号 embedding 更近, 不同型号 embedding 更远。
最后仍然用 prototype 做分类。
```

对应代码:

- Projector: `src/screw_fewshot/models.py`
- SupCon loss: `src/screw_fewshot/losses.py`
- 训练流程: `src/screw_fewshot/train_cli.py`
- 预测流程: `src/screw_fewshot/predict_cli.py`
- SupCon 指标输出: `artifacts_retrained/metrics.json` 里的 `projected_supcon`

## 3. 两条路线总对照图

```mermaid
flowchart TB
    A[图片] --> B[DINOv2 Encoder<br/>冻结]

    B --> C1[Raw DINO embedding<br/>384维]
    C1 --> D1[按类别求平均]
    D1 --> E1[Raw prototypes]
    E1 --> F1[最近 prototype 分类]

    B --> C2[Projector MLP<br/>SupCon 训练]
    C2 --> D2[Projected embedding<br/>256维]
    D2 --> E2[按类别求平均]
    E2 --> F2[SupCon prototypes]
    F2 --> G2[最近 prototype 分类]
```

## 4. 最核心区别

| 对比点 | Raw DINO + Prototype | SupCon + Prototype |
| --- | --- | --- |
| 是否训练参数 | 不训练 | 训练 projector |
| DINOv2 是否训练 | 不训练 | 不训练 |
| embedding 来源 | DINOv2 原始输出 | DINOv2 输出再过 projector |
| embedding 维度 | 384维 | 256维 |
| prototype 怎么来 | raw embedding 按类别平均 | projected embedding 按类别平均 |
| 分类方式 | 和 prototype 比余弦相似度 | 和 prototype 比余弦相似度 |
| 优点 | 简单, 不会因为训练 projector 而过拟合 | 类内更紧, 类间更远, 通常更适合当前任务 |
| 风险 | DINO 原始空间可能没把相似螺丝分开 | projector 可能对小数据过拟合 |

一句话:

```text
Raw DINO + Prototype:
直接拿 DINOv2 的原始向量做最近中心分类。

SupCon + Prototype:
先用 SupCon 训练 projector 改造向量空间, 再做最近中心分类。
```

所以它们不是“分类方式”不同。

它们的分类方式都是 prototype。

真正不同的是:

```text
Raw DINO 用原始 embedding。
SupCon 用训练后的 projected embedding。
```

