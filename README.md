# GF 16 m 马尾藻分割基线

使用 Meta DINOv3 ViT-L/16 SAT-493M、Meta 的 DINOv3 版 ViT-Adapter 和四尺度卷积融合头，输出背景与马尾藻两类得分。

从四波段 TIFF 读出 NIR、R、G，按训练集统计量归一化。模型加载官方卫星权重，将 patch 投影卷积的输入滤波器按顺序设为 RGB 三通道滤波器的均值、原 R 滤波器、原 G 滤波器。冻结 DINOv3 主干，训练 Adapter 和融合头。损失和指标在原 TIFF 标注网格计算。

## 环境

可以在已有 AutoDL 实例上另建 Conda 环境。安装 PyTorch 2.7.1 的 cu118 发行包，现有 SegFormer 环境可继续使用。

```bash
cd /root/dinov3
source /root/miniconda3/etc/profile.d/conda.sh
conda create -y -n gf16-dinov3 python=3.11 pip
conda activate gf16-dinov3
bash setup.sh
```

`setup.sh` 拉取固定版本的 Meta DINOv3 到 `vendor/dinov3`，并检查 CUDA。训练直接读取本地代码、数据和权重。环境打包前可用 `conda env list` 检查新环境路径。

环境参考 [Meta DINOv3](https://github.com/facebookresearch/dinov3#installation) 和 [PyTorch 2.7.1 安装说明](https://pytorch.org/get-started/previous-versions/#v271)。

## 权重和数据

通过 [Meta 官方权重申请入口](https://github.com/facebookresearch/dinov3#pretrained-models) 获取 ViT-L/16 SAT-493M 原版 PyTorch 权重，将 `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` 上传至 `/root/dinov3/weights/`。训练命令也可传入已有权重的绝对路径。

下例复用 `/root/segformer/dataset`。如果已有数据在另一处，修改 `DATA` 即可。数据目录须包含 `images/{train,val,test}` 和 `masks/{train,val,test}`。

## 检查、训练和测试

```bash
cd /root/dinov3
source /root/miniconda3/etc/profile.d/conda.sh
conda activate gf16-dinov3

DATA=/root/segformer/dataset
WEIGHTS=/root/dinov3/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
RUN=outputs/gf16m_sat_s42

python train.py --data-root "$DATA" --weights "$WEIGHTS" --check
bash run.sh "$DATA" "$WEIGHTS" "$RUN"
```

正式配置为 256×256 输入、种子 42、100 轮、交叉熵、物理 batch 1 和梯度累积 8 步。首个命令检查一次训练所需的前向、反向和优化器更新，并报告峰值显存。这套 GF 16 m 划分有 700 张训练图、87 张验证图和 89 张测试图。训练按验证集马尾藻 IoU 保存最佳权重，测试用 `checkpoints/best.pt`。单独重跑测试可用以下命令。

```bash
python evaluate.py --data-root "$DATA" --weights "$WEIGHTS" \
    --checkpoint "$RUN/checkpoints/best.pt" --split test
```

要续训，在原训练参数后加 `--resume "$RUN/checkpoints/last.pt"`。要跑 512 输入或增加 Lovász，请使用新的输出目录，并添加 `--input-scale 2` 或 `--lovasz-weight 0.1`。

训练曲线位于 `$RUN/metrics.csv`。测试总体指标和逐图指标分别位于 `$RUN/evaluation/test/metrics.json` 和 `$RUN/evaluation/test/per_image_metrics.csv`。训练权重仅保存 Adapter 与融合头的状态，后续评估还需要同一份 SAT-493M 权重。

Meta 源码的可变形注意力前向使用 PyTorch 网格采样。本项目沿用该运算，通过 PyTorch 自动求导训练 Adapter，无需另编译 CUDA 扩展。
