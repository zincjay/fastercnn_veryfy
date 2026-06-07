# Google Colab 运行指南

本项目可以在 Google Colab 上完全运行。本指南提供适配的操作步骤。

---

## 步骤 1: 挂载 Google Drive（可选，推荐）

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
```

---

## 步骤 2: 上传或克隆项目到 Colab

在 Colab 文件浏览器右键上传 `faster_rcnn_project.zip`，或执行：

```python
import zipfile
import os

# 如果你已经把 zip 上传到了 MyDrive：
# !unzip /content/drive/MyDrive/faster_rcnn_project.zip -d /content/

# 或者，如果你是从本地上传的：
uploaded = files.upload()  # 选择本地的 faster_rcnn_project.zip
for fn in uploaded.keys():
    with zipfile.ZipFile(fn, 'r') as zip_ref:
        zip_ref.extractall('/content/')

%cd /content/faster_rcnn_project
!ls
```

---

## 步骤 3: 安装依赖（Colab 已预装大部分）

```python
!pip install pycocotools matplotlib numpy tqdm pillow

# 验证 PyTorch 安装
import torch
import torchvision
print(f"PyTorch: {torch.__version__}")
print(f"TorchVision: {torchvision.__version__}")
```

---

## 步骤 4: 运行项目

### 4.1 下载 PASCAL VOC 2007 数据集

```python
%cd /content/faster_rcnn_project
!python src/download_voc.py
```

或者在 Colab 上手动下载并解压：

```python
import os
os.makedirs('/content/faster_rcnn_project/data', exist_ok=True)
%cd /content/faster_rcnn_project/data

!wget http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar
!tar -xvf VOCtest_06-Nov-2007.tar
```

### 4.2 单图推理验证

上传一张测试图片（例如 `demo.jpg`）到 `/content/faster_rcnn_project/`

```python
%cd /content/faster_rcnn_project
!python src/faster_rcnn_verify.py --mode single --image demo.jpg

# 查看可视化结果
from IPython.display import Image
Image('/content/faster_rcnn_project/output/visualizations/detection_demo.jpg')
```

### 4.3 批量推理与评估

```python
# 批量推理 VOC test 集
!python src/faster_rcnn_verify.py --mode batch

# 评估 mAP
!python src/evaluate_voc.py

# 生成对比图表
!python src/compare_results.py
```

---

## 步骤 5: 查看结果

```python
# 查看图表
from IPython.display import Image, display

display(Image('/content/faster_rcnn_project/output/evaluation/figures/mAP_table3_comparison.png'))
display(Image('/content/faster_rcnn_project/output/evaluation/figures/per_class_ap_comparison.png'))
```

---

## 完整 Colab 一键运行脚本（复制到 Colab 单元格）

```python
# 1. 挂载 Google Drive (可选)
try:
    from google.colab import drive
    drive.mount('/content/drive')
    %cd /content/drive/MyDrive/
except:
    print("未挂载 Google Drive，使用临时目录")
    %cd /content/

# 2. 准备项目目录
import os
os.makedirs('/content/faster_rcnn_project', exist_ok=True)
%cd /content/faster_rcnn_project

# 3. 安装依赖
!pip install -q pycocotools matplotlib numpy tqdm pillow

# 4. 创建目录结构
os.makedirs('src', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('output/detections', exist_ok=True)
os.makedirs('output/visualizations', exist_ok=True)
os.makedirs('output/evaluation/figures', exist_ok=True)
os.makedirs('docs', exist_ok=True)
os.makedirs('paper', exist_ok=True)
os.makedirs('report', exist_ok=True)

# 5. 复制或下载核心代码 (你需要先手动上传到 Colab 或粘贴进来)
# 此处仅展示如何调用，实际使用前请上传以下文件到 src/:
#   faster_rcnn_verify.py, evaluate_voc.py, compare_results.py, download_voc.py

# 6. 快速开始
print("""
接下来你可以：
1. 上传 src/ 文件夹下的 4个 .py 文件
2. 运行: !python src/download_voc.py (下载数据)
3. 运行: !python src/faster_rcnn_verify.py --mode single --image <你的图片>
4. 运行: !python src/faster_rcnn_verify.py --mode batch (批量推理)
5. 运行: !python src/evaluate_voc.py (评估 mAP)
""")
```

---

## 常见 Colab 问题

| 问题 | 解决 |
|------|------|
| `ModuleNotFoundError: No module named 'src'` | 用 `%cd /content/faster_rcnn_project` 确认工作目录 |
| `FileNotFoundError: data/VOCdevkit/...` | 运行 `!python src/download_voc.py` 下载数据集 |
| 图片上传后找不到 | 使用 `!ls /content/faster_rcnn_project/` 查看，`!mv` 移动文件 |
| `CUDA out of memory` | 在配置中把 `DEVICE` 改为 `cpu` |
| 下载数据集太慢 | 在本机下载后，使用 Google Drive 上传，Colab 挂载读取 |

---

## 快速参考：Colab 与本地路径对比

| 本地 | Colab |
|------|-------|
| `d:\qq下载文件\CV_coding-woek\faster_rcnn_project\` | `/content/faster_rcnn_project/` |
| `data\VOCdevkit\` | `/content/faster_rcnn_project/data/VOCdevkit/` |
| `output\visualizations\` | `/content/faster_rcnn_project/output/visualizations/` |

---

## 替代方案：直接使用 TorchVision 官方教程

如果你想更简单，可以直接参考：
- PyTorch 官方 Colab: https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html
- TorchVision Object Detection: https://pytorch.org/vision/stable/models/faster_rcnn.html
