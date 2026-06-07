"""
Faster R-CNN 快速验证脚本
使用 TorchVision 预训练模型（路线一：官方库快速验证）
在 PASCAL VOC 2007 数据集上进行推理验证

用途：
  1. 单张图片推理与可视化
  2. 批量推理生成检测结果
  3. 与论文 Table 3/Table 6 数据对比

数据集要求：PASCAL VOC 2007 test 集
论文基准：VGG-16, RPN共享, 300 proposals => 69.9% mAP (Table 3)
"""

import os
import json
import torch
import torchvision
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict


# ============================================================
# 配置参数
# ============================================================
class Config:
    # VOC数据集路径 (需先运行 download_voc.py 下载)
    VOC_ROOT = Path("data/VOCdevkit")
    VOC2007_JPEG = VOC_ROOT / "VOC2007/JPEGImages"
    VOC2007_ANN = VOC_ROOT / "VOC2007/Annotations"
    VOC2007_IMAGESETS = VOC_ROOT / "VOC2007/ImageSets/Main"

    # 输出目录
    OUTPUT_DIR = Path("output")
    DETECTION_DIR = OUTPUT_DIR / "detections"       # 检测结果
    VISUALIZATION_DIR = OUTPUT_DIR / "visualizations" # 可视化图片

    # 模型配置
    MODEL_NAME = "fasterrcnn_resnet50_fpn"
    CONFIDENCE_THRESHOLD = 0.5   # 置信度阈值
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # VOC 20个类别 (背景=0, 类别索引从1开始)
    VOC_CLASSES = [
        "background",
        "aeroplane", "bicycle", "bird", "boat", "bottle",
        "bus", "car", "cat", "chair", "cow",
        "diningtable", "dog", "horse", "motorbike", "person",
        "pottedplant", "sheep", "sofa", "train", "tvmonitor",
    ]

    # COCO -> VOC 类别映射 (TorchVision预训练模型输出COCO标签)
    # Faster R-CNN 预训练模型使用COCO的91类索引, 其中跳过了12个空类
    COCO_TO_VOC = {
        1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat', 5: 'bottle',
        6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow',
        11: 'diningtable', 12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person',
        16: 'pottedplant', 17: 'sheep', 18: 'sofa', 19: 'train', 20: 'tvmonitor',
    }


cfg = Config()


# ============================================================
# 模型加载
# ============================================================
def load_model():
    """加载 TorchVision 预训练的 Faster R-CNN 模型"""
    print(f"[INFO] 加载模型: {cfg.MODEL_NAME}")
    print(f"[INFO] 设备: {cfg.DEVICE}")

    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    model.to(cfg.DEVICE)
    model.eval()

    print(f"[INFO] 预训练数据集: COCO")
    print(f"[INFO] 类别数: {len(weights.meta['categories'])}")
    return model, weights


# ============================================================
# 单张图片推理与可视化
# ============================================================
def detect_single_image(model, image_path, save_result=True):
    """对单张图片进行目标检测并可视化"""
    print(f"\n[INFO] 处理图片: {image_path}")

    image = Image.open(image_path).convert("RGB")
    original_image = image.copy()

    # 预处理
    transform = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT.transforms()
    img_tensor = transform(image).to(cfg.DEVICE)

    # 推理
    with torch.no_grad():
        prediction = model([img_tensor])[0]

    # 提取结果
    boxes = prediction["boxes"].cpu()
    scores = prediction["scores"].cpu()
    labels = prediction["labels"].cpu()

    # 筛选高置信度检测
    keep = scores >= cfg.CONFIDENCE_THRESHOLD
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    print(f"[INFO] 检测到 {len(boxes)} 个目标 (置信度 >= {cfg.CONFIDENCE_THRESHOLD})")

    # 打印检测结果
    coco_categories = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        class_name = coco_categories[label.item()]
        print(f"  [{i+1}] {class_name}: 置信度={score:.3f}, "
              f"框=({box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f})")

    # 可视化
    if save_result:
        os.makedirs(cfg.VISUALIZATION_DIR, exist_ok=True)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(original_image)

        colors = plt.cm.rainbow(np.linspace(0, 1, len(coco_categories)))

        for box, score, label in zip(boxes, scores, labels):
            class_name = coco_categories[label.item()]
            x1, y1, x2, y2 = box.numpy()
            w, h = x2 - x1, y2 - y1

            color = colors[label.item() % len(colors)]
            rect = patches.Rectangle(
                (x1, y1), w, h, linewidth=2,
                edgecolor=color, facecolor="none"
            )
            ax.add_patch(rect)
            ax.text(
                x1, y1 - 5, f"{class_name}: {score:.2f}",
                fontsize=8, color="white",
                bbox=dict(boxstyle="round", facecolor=color, alpha=0.7)
            )

        ax.axis("off")
        save_path = cfg.VISUALIZATION_DIR / f"detection_{Path(image_path).stem}.jpg"
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"[INFO] 可视化结果已保存: {save_path}")

    return boxes, scores, labels


# ============================================================
# 批量推理 (VOC 格式输出)
# ============================================================
def batch_inference_voc(model, image_list_file, class_filter=None):
    """
    批量推理 VOC 数据集, 生成 VOC 格式检测结果

    Args:
        model: 加载好的模型
        image_list_file: ImageSets/Main/test.txt 的路径
        class_filter: 指定的类别列表, None 表示检测所有COCO类别
    """
    os.makedirs(cfg.DETECTION_DIR, exist_ok=True)

    with open(image_list_file, "r") as f:
        image_ids = [line.strip() for line in f if line.strip()]

    print(f"\n[INFO] 批量推理 {len(image_ids)} 张图片...")

    all_results = defaultdict(list)

    transform = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT.transforms()

    for image_id in tqdm(image_ids):
        img_path = cfg.VOC2007_JPEG / f"{image_id}.jpg"
        if not img_path.exists():
            print(f"[WARN] 图片不存在: {img_path}")
            continue

        image = Image.open(img_path).convert("RGB")
        original_w, original_h = image.size

        img_tensor = transform(image).to(cfg.DEVICE)

        with torch.no_grad():
            prediction = model([img_tensor])[0]

        boxes = prediction["boxes"].cpu()
        scores = prediction["scores"].cpu()
        labels = prediction["labels"].cpu()

        keep = scores >= cfg.CONFIDENCE_THRESHOLD
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]

        for box, score, label in zip(boxes, scores, labels):
            if class_filter and label.item() not in class_filter:
                continue

            cls_name = cfg.COCO_TO_VOC.get(label.item())
            if cls_name is None:
                continue

            x1, y1, x2, y2 = box.numpy()
            all_results[cls_name].append({
                "image_id": image_id,
                "confidence": score.item(),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "img_size": [original_w, original_h],
            })

    # 保存为JSON
    result_file = cfg.DETECTION_DIR / "voc2007_test_detections.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # 统计
    total = sum(len(v) for v in all_results.values())
    print(f"[INFO] 共检测到 {total} 个目标, 分布在 {len(all_results)} 个类别")
    print(f"[INFO] 结果已保存: {result_file}")

    return all_results


# ============================================================
# 与论文 Table 3 数据对比
# ============================================================
def compare_with_paper():
    """
    显示本实验与论文 Table 3 的对比

    论文 Table 3 数据 (VOC 2007 test, VGG-16):
      RPN共享, 300 proposals => 69.9% mAP
      RPN+Fast R-CNN (无共享) => 68.5% mAP
      Selective Search proposals => 66.9% mAP

    本实验:
      TorchVision fasterrcnn_resnet50_fpn (COCO预训练, COCO评估)
      注：TorchVision实现与论文VGG-16版本不同, 此处提供参考对比
    """
    print("\n" + "=" * 70)
    print("论文 Table 3 数据对比 (VOC 2007 test)")
    print("=" * 70)
    print(f"{'配置':<40} {'论文 mAP':<12} {'说明'}")
    print("-" * 70)
    print(f"{'RPN + Fast R-CNN (共享特征, 300 proposals)':<40} {'69.9%':<12} {'论文 Table 3, VGG-16'}")
    print(f"{'RPN + Fast R-CNN (无共享)':<40} {'68.5%':<12} {'论文 Table 3, VGG-16'}")
    print(f"{'Fast R-CNN + SS proposals':<40} {'66.9%':<12} {'论文 Table 3, VGG-16'}")
    print(f"{'Fast R-CNN + EB proposals':<40} {'65.7%':<12} {'论文 Table 3, VGG-16'}")
    print("-" * 70)
    print(f"{'TorchVision ResNet-50 FPN (本实验)':<40} {'待评估':<12} {'COCO预训练, 20 VOC类'}")
    print("=" * 70)

    # 论文 Table 6 - 各类别AP (VOC 2007 test)
    paper_table6 = {
        "aeroplane": 70.0, "bicycle": 80.6, "bird": 70.1,
        "boat": 57.3, "bottle": 49.9, "bus": 78.2,
        "car": 80.4, "cat": 82.0, "chair": 52.2,
        "cow": 75.3, "diningtable": 67.2, "dog": 80.3,
        "horse": 79.6, "motorbike": 75.0, "person": 76.3,
        "pottedplant": 39.1, "sheep": 68.3, "sofa": 67.3,
        "train": 81.1, "tvmonitor": 68.0,
    }

    print(f"\n论文 Table 6 - 各类别 AP (VOC 2007 test, VGG-16)")
    print("-" * 50)
    print(f"{'类别':<20} {'论文 AP (%)'}")
    print("-" * 50)
    for cls_name, ap in paper_table6.items():
        print(f"{cls_name:<20} {ap:.1f}%")
    print(f"\n{'mAP':<20} {69.9:.1f}%")


# ============================================================
# 主函数
# ============================================================
def main():
    """主函数：根据模式选择功能"""
    import argparse

    parser = argparse.ArgumentParser(description="Faster R-CNN 快速验证")
    parser.add_argument(
        "--mode", type=str, default="single",
        choices=["single", "batch", "compare", "all"],
        help="运行模式: single=单图推理, batch=批量推理, compare=论文对比, all=全部"
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="单张图片路径 (mode=single 时使用)"
    )
    parser.add_argument(
        "--test_list", type=str, default=None,
        help="VOC test 图片列表路径 (mode=batch 时使用)"
    )
    args = parser.parse_args()

    # 加载模型
    model, weights = load_model()

    if args.mode in ["single", "all"]:
        if args.image:
            detect_single_image(model, args.image)
        else:
            print("[INFO] 未指定图片, 跳过单图推理")
            print("[INFO] 用法: python faster_rcnn_verify.py --mode single --image your_image.jpg")

    if args.mode in ["batch", "all"]:
        if args.test_list:
            all_results = batch_inference_voc(model, args.test_list)
        else:
            test_path = cfg.VOC2007_IMAGESETS / "test.txt"
            if test_path.exists():
                all_results = batch_inference_voc(model, test_path)
            else:
                print("[WARN] test.txt 不存在，请先运行 download_voc.py 下载数据集")
                print(f"[INFO] 期望路径: {test_path}")

    if args.mode in ["compare", "all"]:
        compare_with_paper()


if __name__ == "__main__":
    main()
