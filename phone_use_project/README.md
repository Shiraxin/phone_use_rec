# K700 Pure Phone-Viewing Detection Project

目标：只使用 Kinetics-700/Kinetics 数据集中筛选出的高纯净 `texting` 视频，构建“看手机/玩手机”行为识别模型。项目包含：

1. KaggleHub 下载数据集
2. K700 标注解析与 `texting` 类粗筛
3. YOLO 手机/人体检测 + YOLO-Pose 关键点精筛
4. 自动生成 pure / review / reject 三类清洗结果
5. 构建正样本与困难负样本
6. 训练 100 epoch 行为分类模型
7. 引入 AMP、MixUp、FGSM 对抗训练、EMA、早停、余弦退火等策略
8. 推理封装

> 注意：本项目不能保证任何数据集天然 100% 纯净，因此采用“标签粗筛 + 视觉规则精筛 + 低置信人工复核”的方式最大化纯净度。

## 安装

```bash
pip install -r requirements.txt
```

## 数据下载

```bash
python scripts/01_download_kaggle.py --dataset sabahesaraki/kinetics-dataset
```

## K700 视频筛选

```bash
python scripts/02_filter_k700_texting.py \
  --dataset_root /path/to/kaggle/dataset \
  --out_dir data/phone_clean \
  --yolo_det yolov8n.pt \
  --yolo_pose yolov8n-pose.pt \
  --frames 16
```

输出：

```text
data/phone_clean/
  pure/       自动高置信保留
  review/     建议人工复核
  reject/     自动剔除
  manifest.csv
```

## 训练 100 epoch

```bash
python scripts/03_train_phone_classifier.py \
  --manifest data/phone_clean/manifest_train.csv \
  --val_manifest data/phone_clean/manifest_val.csv \
  --epochs 100 \
  --batch_size 8 \
  --use_amp \
  --use_mixup \
  --use_fgsm \
  --model efficientnet_b0
```

## 推理

```bash
python scripts/04_predict_video.py \
  --video phone.mp4 \
  --checkpoint outputs/best.pt
```
