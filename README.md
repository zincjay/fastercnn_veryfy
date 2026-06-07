# Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks

> **论文复现项目 — 计算机视觉课程项目**
>
> 论文: Ren S, He K, Girshick R, Sun J. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks."
> *Advances in Neural Information Processing Systems (NeurIPS)*, 2015.
>
> 使用 **TorchVision 官方预训练模型** 在 PASCAL VOC 2007 上进行快速验证。

---

## 目录架构

```
faster_rcnn_project/
├── README.md                           # 项目说明 (本文件)
│
├── src/                                # 源代码
│   ├── __init__.py                     # 包初始化
│   ├── faster_rcnn_verify.py           # 快速验证推理脚本
│   ├── evaluate_voc.py                 # mAP 评估脚本
│   ├── compare_results.py              # 对比可视化与图表生成
│   └── download_voc.py                 # 数据集下载脚本
│
├── data/                               # 数据集目录
│   └── VOCdevkit/                      # (下载后自动生成)
│       └── VOC2007/
│           ├── JPEGImages/             # 测试图片 (.jpg)
│           ├── Annotations/            # XML 标注
│           └── ImageSets/Main/         # 图片列表 (test.txt)
│
├── output/                             # 输出目录
│   ├── detections/                     # 检测结果 (JSON)
│   │   └── voc2007_test_detections.json
│   ├── visualizations/                 # 检测可视化图 (.jpg)
│   └── evaluation/                     # 评估结果
│       ├── evaluation_results.json     # mAP 等量化指标
│       └── figures/                    # 对比图表 (.png)
│           ├── mAP_table3_comparison.png
│           ├── per_class_ap_comparison.png
│           ├── anchor_ablation_table8.png
│           ├── proposal_comparison_table2.png
│           ├── rcnn_evolution.png
│           └── results_tables.md
│
├── docs/                               # 参考文档
│   ├── 验证fastercnn计划.md            # 复现验证计划
│   └── 课程项目报告模板.txt            # 报告模板要求
│
├── paper/                              # 论文原文
│   └── Ren_He_Girshick_Sun_Faster_RCNN_NeurIPS_2015.pdf
│
└── report/                             # 课程报告
    └── FasterRCNN课程项目报告.md        # 完整项目报告
```

---

## 快速开始

### 1. 环境要求

| 依赖 | 最低版本 | 说明 |
|------|----------|------|
| Python | 3.8+ | |
| PyTorch | 1.10+ | CUDA 可选 |
| TorchVision | 0.11+ | 含 Faster R-CNN 模型 |
| matplotlib | 3.3+ | 可视化 |
| numpy | 1.19+ | |
| tqdm | 4.50+ | 进度条 |
| Pillow | 8.0+ | 图像处理 |

### 2. 安装依赖

```bash
# 创建虚拟环境
conda create -n faster_rcnn python=3.8
conda activate faster_rcnn

# 安装 PyTorch (选择对应 CUDA 版本)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install matplotlib numpy tqdm pillow pycocotools
```

### 3. 一键运行

```bash
cd faster_rcnn_project

# Step 1: 下载 PASCAL VOC 2007 数据集 (~430 MB)
python src/download_voc.py

# Step 2: 单图推理验证 (用 demo.jpg 替换为你的图片)
python src/faster_rcnn_verify.py --mode single --image demo.jpg

# Step 3: 批量推理 VOC 2007 test 集 (4952张图片)
python src/faster_rcnn_verify.py --mode batch

# Step 4: 计算 mAP 评估指标
python src/evaluate_voc.py

# Step 5: 生成对比图表
python src/compare_results.py

# Step 6: 查看论文基准对比
python src/faster_rcnn_verify.py --mode compare
```

---

## 各脚本详细说明

### `faster_rcnn_verify.py` — 快速验证推理

| 模式 | 命令 | 功能 |
|------|------|------|
| single | `--mode single --image <path>` | 单张图片推理 + 可视化 |
| batch | `--mode batch` | 批量推理 VOC 2007 test |
| compare | `--mode compare` | 显示论文 Table 3/6 基准 |
| all | `--mode all --image <path>` | 全部模式 |

**输出：**
- `output/visualizations/detection_*.jpg` — 带检测框的可视化图
- `output/detections/voc2007_test_detections.json` — 检测结果 JSON

### `evaluate_voc.py` — 官方评估

计算 PASCAL VOC 标准 mAP 指标：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--results` | `output/detections/voc2007_test_detections.json` | 检测结果路径 |
| `--iou` | `0.5` | IoU 阈值 |
| `--test_list` | `data/VOCdevkit/VOC2007/ImageSets/Main/test.txt` | 测试集列表 |

**评估指标：**
$$ \text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN} $$

**输出：**
- `output/evaluation/evaluation_results.json` — 完整评估报告 (mAP, per-class AP, TP/FP/FN)

### `compare_results.py` — 可视化对比

| 参数 | 功能 |
|------|------|
| (无) | 生成全部 5 张对比图表 |
| `--bar_only` | 仅生成各类别 AP 柱状图 |
| `--mAP_only` | 仅生成 mAP 对比图 |
| `--ablation_only` | 仅生成锚点消融图 |
| `--tables_only` | 仅输出 Markdown 表格 |

**输出图表：**

| 图表 | 对应论文 | 内容 |
|------|----------|------|
| `mAP_table3_comparison.png` | Table 3 | 不同方法 mAP 对比 |
| `per_class_ap_comparison.png` | Table 6 | 20类 AP 柱状图 |
| `anchor_ablation_table8.png` | Table 8 | 锚点消融实验 |
| `proposal_comparison_table2.png` | Table 2 | proposal数量 vs mAP |
| `rcnn_evolution.png` | — | R-CNN系列演化 |
| `results_tables.md` | — | 可嵌入报告的表格 |

### `download_voc.py` — 数据集下载

| 参数 | 功能 |
|------|------|
| `python download_voc.py` | 下载 VOC 2007 test (~430 MB) |
| `python download_voc.py --all` | 下载全部 VOC 2007+2012 |
| `python download_voc.py --check` | 仅检查完整性 |

---

## 论文基准数据

### Table 3: 不同方法对比 (VOC 2007 test, VGG-16)

| 方法 | mAP | 速度 |
|------|-----|------|
| RPN + Fast R-CNN (共享, 300 proposals) | 69.9% | 5 fps |
| RPN + Fast R-CNN (无共享) | 68.5% | — |
| Fast R-CNN + Selective Search | 66.9% | 0.5 fps |
| Fast R-CNN + EdgeBoxes | 65.7% | — |

### Table 8: 锚点消融

| 配置 | mAP |
|------|-----|
| 1 尺度, 1 比例 | 65.2% |
| 1 尺度, 3 比例 | 67.9% |
| 3 尺度, 1 比例 | 69.8% |
| **3 尺度, 3 比例 (默认)** | **69.9%** |

---

## 资源链接

### 论文
- arXiv: https://arxiv.org/abs/1506.01497
- NeurIPS 2015: https://dl.acm.org/doi/abs/10.5555/2969239.2969250

### 官方实现
- GitHub (Caffe): https://github.com/ShaoqingRen/faster_rcnn
- PyTorch (TorchVision): https://pytorch.org/vision/stable/models/faster_rcnn.html
- MMDetection: https://github.com/open-mmlab/mmdetection
- Detectron2: https://github.com/facebookresearch/detectron2

### 数据集
- PASCAL VOC: http://host.robots.ox.ac.uk/pascal/VOC/

---

## 常见问题

| 问题 | 解决方案 |
|------|----------|
| `pycocotools` 安装失败 (Windows) | `pip install pycocotools-windows` |
| CUDA out of memory | 设置 `Config.DEVICE = "cpu"` 或减小 batch |
| 数据集下载慢 | 手动下载 `.tar` 文件放入 `data/` 目录 |
| 模型权重下载慢 | 手动下载放入 `~/.cache/torch/hub/checkpoints/` |
| test.txt 不存在 | 运行 `python src/download_voc.py --check` 自动生成 |

---

## 引用

```bibtex
@inproceedings{ren2015faster,
  title={Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks},
  author={Ren, Shaoqing and He, Kaiming and Girshick, Ross and Sun, Jian},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2015}
}
```
