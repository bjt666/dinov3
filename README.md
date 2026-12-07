# GF 16 m 马尾藻分割基线

使用 Meta DINOv3 ViT-L/16 SAT-493M、Meta 的 DINOv3 版 ViT-Adapter 和四尺度卷积融合头，输出背景与马尾藻两类得分。

从四波段 TIFF 读出 NIR、R、G，按训练集统计量归一化。模型加载官方卫星权重，将 patch 投影卷积的输入滤波器按顺序设为 RGB 三通道滤波器的均值、原 R 滤波器、原 G 滤波器。冻结 DINOv3 主干，训练 Adapter 和融合头。损失和指标在原 TIFF 标注网格计算。

## 环境

新建 AutoDL 实例时选择 **PyTorch 2.8.0 / Python 3.12（Ubuntu 22.04）/ CUDA 12.8** 的基础镜像。项目直接使用镜像默认的 `python`、PyTorch 和 torchvision。Meta DINOv3 要求 Python 3.11 或更新版本、PyTorch 2.7.1 或更新版本。

```bash
cd /root/dinov3
bash setup.sh
```

`setup.sh` 先检查镜像的 Python、PyTorch、torchvision 和 GPU，再用 GitHub 官方压缩包准备固定版本的 Meta DINOv3 源码。项目依赖通过 `pip --no-deps` 安装，保留镜像原有的 PyTorch、torchvision 和 CUDA。训练直接读取本地代码、数据和权重。

如果服务器连接 GitHub 不稳定，可以在本地下载 [同一版本的 Meta 源码压缩包](https://codeload.github.com/facebookresearch/dinov3/tar.gz/6876159a11b4df116f30f667f8c9888617df0751)，上传后运行 `META_DINOV3_ARCHIVE=/root/dinov3-source.tar.gz bash setup.sh`。

环境参考 [AutoDL 基础镜像](https://www.autodl.com/docs/base_config/) 和 [Meta DINOv3](https://github.com/facebookresearch/dinov3#installation)。

## 权重和数据

通过 [Meta 官方权重申请入口](https://github.com/facebookresearch/dinov3#pretrained-models) 获取 ViT-L/16 SAT-493M 原版 PyTorch 权重，将 `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` 上传至 `/root/dinov3/weights/`。训练命令也可传入已有权重的绝对路径。

下例复用 `/root/segformer/dataset`。如果已有数据在另一处，修改 `DATA` 即可。数据目录须包含 `images/{train,val,test}` 和 `masks/{train,val,test}`。

## 检查、训练和测试

```bash
cd /root/dinov3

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

## 低学习率对照

使用同一份 SAT-493M 权重重新训练 Adapter 和分割头，学习率由 `6e-4` 调为 `2e-4`。其余默认训练设置沿用基线。训练中间的验证指标保存在 `outputs/gf16m_sat_lr2e4_s42/metrics.csv`。训练结束自动用最佳权重复评验证集，结果保存在 `outputs/gf16m_sat_lr2e4_s42/evaluation/val/metrics.json`。

```bash
bash run.sh --low-lr "$DATA" "$WEIGHTS"
```

续训这一组时保留 `--low-lr` 选项。

```bash
bash run.sh --low-lr "$DATA" "$WEIGHTS" \
    --resume outputs/gf16m_sat_lr2e4_s42/checkpoints/last.pt
```

## 输出文件

训练曲线位于 `$RUN/metrics.csv`。测试总体指标和逐图指标分别位于 `$RUN/evaluation/test/metrics.json` 和 `$RUN/evaluation/test/per_image_metrics.csv`。训练权重仅保存 Adapter 与融合头的状态，后续评估还需要同一份 SAT-493M 权重。

Meta 源码的可变形注意力前向使用 PyTorch 网格采样。本项目沿用该运算，通过 PyTorch 自动求导训练 Adapter，无需另编译 CUDA 扩展。

## 整景 TIFF 滑窗预测

从一张原始 B/G/R/NIR 四波段 TIFF 生成同尺寸的马尾藻掩膜。脚本从训练检查点读取波段索引、归一化、训练输入倍率和推理精度，并加载训练时使用的 SAT-493M 骨干权重。整景预测单独安装 Rasterio。

```bash
cd /root/dinov3
python -m pip install --only-binary=:all: -r requirements-mosaic.txt

python predict_mosaic.py \
    --weights /root/dinov3/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --checkpoint /root/dinov3/outputs/gf16m_sat_lr2e4_b8_s42/checkpoints/best.pt \
    --input /root/dinov3/data/gf_scene.tif \
    --output /root/dinov3/outputs/gf_scene_dinov3_mask.tif \
    --save-probabilities
```

将 `--checkpoint` 和 `--input` 改为实际文件路径。默认窗口是 256×256，步长 192。重叠区融合前景概率后按 0.5 阈值生成掩膜。输出继承原图的像元网格和空间参考，像素值为 0（背景）、255（马尾藻）、127（无数据）。设置 `--save-probabilities` 可额外输出文件名带 `_probability` 的前景概率 TIFF。已有输出请换用新的文件名。
