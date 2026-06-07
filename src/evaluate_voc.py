"""
Faster R-CNN 官方评估脚本
计算 PASCAL VOC 格式的 mAP (平均精度均值)

评估指标说明：
  - Precision (精确率) = TP / (TP + FP)
  - Recall (召回率)    = TP / (TP + FN)
  - AP (平均精度)       = P-R 曲线下面积 (VOC使用11点插值)
  - mAP                 = 所有类别AP的平均值

数据格式：
  输入:
    - 检测结果: output/detections/voc2007_test_detections.json
    - 标准标注: data/VOCdevkit/VOC2007/Annotations/*.xml
  输出:
    - mAP 汇总表
    - 各类别 AP 详细表
    - P-R 曲线数据

用法：
  python evaluate_voc.py                    # 评估所有类别
  python evaluate_voc.py --results output/detections/voc2007_test_detections.json
  python evaluate_voc.py --iou 0.5          # 自定义 IoU 阈值
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from xml.etree import ElementTree as ET


# ============================================================
# 配置
# ============================================================
VOC_ROOT = Path("data/VOCdevkit")
VOC2007_ANN = VOC_ROOT / "VOC2007/Annotations"
VOC2007_IMAGESETS = VOC_ROOT / "VOC2007/ImageSets/Main"
OUTPUT_DIR = Path("output")
EVAL_OUTPUT = OUTPUT_DIR / "evaluation"


# VOC 20类
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# 论文 Table 6 基准数据 (VOC 2007 test, VGG-16)
PAPER_TABLE6 = {
    "aeroplane": 70.0, "bicycle": 80.6, "bird": 70.1,
    "boat": 57.3, "bottle": 49.9, "bus": 78.2,
    "car": 80.4, "cat": 82.0, "chair": 52.2,
    "cow": 75.3, "diningtable": 67.2, "dog": 80.3,
    "horse": 79.6, "motorbike": 75.0, "person": 76.3,
    "pottedplant": 39.1, "sheep": 68.3, "sofa": 67.3,
    "train": 81.1, "tvmonitor": 68.0,
}
PAPER_MAP = 69.9  # 论文 Table 3 mAP


# ============================================================
# 解析 VOC XML 标注
# ============================================================
def parse_voc_annotation(xml_path):
    """解析 VOC 格式的 XML 标注文件"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)

    objects = []
    for obj in root.findall("object"):
        class_name = obj.find("name").text
        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)
        objects.append({
            "class": class_name,
            "bbox": [xmin, ymin, xmax, ymax],  # xyxy 格式
        })

    return {"size": [img_w, img_h], "objects": objects}


def load_ground_truth(image_list_file=None):
    """加载 VOC2007 test 集的标准标注"""
    if image_list_file is None:
        image_list_file = VOC2007_IMAGESETS / "test.txt"

    if not Path(image_list_file).exists():
        print(f"[错误] 图片列表不存在: {image_list_file}")
        print("请先运行: python download_voc.py")
        return None

    with open(image_list_file, "r") as f:
        image_ids = [line.strip() for line in f if line.strip()]

    gt = defaultdict(list)  # {class_name: [{"image_id": ..., "bbox": [...], "difficult": ...}, ...]}

    for img_id in image_ids:
        ann_path = VOC2007_ANN / f"{img_id}.xml"
        if not ann_path.exists():
            continue

        annotation = parse_voc_annotation(ann_path)
        for obj in annotation["objects"]:
            gt[obj["class"]].append({
                "image_id": img_id,
                "bbox": obj["bbox"],  # [xmin, ymin, xmax, ymax]
                "difficult": False,   # VOC difficult 标志
            })

    return gt


# ============================================================
# IoU 计算
# ============================================================
def compute_iou(box1, box2):
    """
    计算两个边界框的 IoU

    Args:
        box1, box2: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


# ============================================================
# 计算 Average Precision (VOC 11点插值)
# ============================================================
def compute_ap_voc11(recall, precision):
    """
    VOC 11点插值法计算 AP

    在 recall = [0.0, 0.1, ..., 1.0] 共11个点做插值,
    取该点右侧所有 precision 的最大值, 然后平均
    """
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        if np.any(recall >= t):
            max_precision = np.max(precision[recall >= t])
            ap += max_precision / 11
    return ap


def compute_ap_all_points(recall, precision):
    """计算所有点的 AP (COCO 风格, 所有 recall 点)"""
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))

    # 使 precision 单调递减
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])

    # 计算曲线下面积
    indices = np.where(recall[1:] != recall[:-1])[0]
    ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])
    return ap


# ============================================================
# 主评估函数
# ============================================================
def evaluate_detections(detections, ground_truth, iou_threshold=0.5, class_name=None):
    """
    评估检测结果

    Args:
        detections: 检测结果, 格式: [{"image_id": ..., "confidence": ..., "bbox": [x,y,w,h]}, ...]
        ground_truth: 标准标注列表
        iou_threshold: IoU 阈值 (默认0.5)
        class_name: 类别名称 (用于日志)

    Returns:
        dict: {"ap": ..., "precision": [...], "recall": [...], "tp": ..., "fp": ..., "n_gt": ...}
    """
    # 按置信度降序排列
    detections = sorted(detections, key=lambda x: x["confidence"], reverse=True)

    n_gt = len(ground_truth)
    n_det = len(detections)

    if n_gt == 0:
        return {"ap": 0.0, "precision": [], "recall": [], "tp": 0, "fp": 0, "n_gt": 0}

    # 记录哪些 GT 已被匹配
    gt_matched = {i: False for i in range(n_gt)}

    tp = np.zeros(n_det)
    fp = np.zeros(n_det)

    for i, det in enumerate(detections):
        img_id = det["image_id"]
        det_bbox = det["bbox"]  # [x, y, w, h]

        # 转换为 [xmin, ymin, xmax, ymax]
        det_xyxy = [det_bbox[0], det_bbox[1], det_bbox[0] + det_bbox[2], det_bbox[1] + det_bbox[3]]

        best_iou = 0.0
        best_gt_idx = -1

        # 找最佳匹配的 GT
        for gt_idx, gt in enumerate(ground_truth):
            if gt["image_id"] != img_id:
                continue
            if gt_matched[gt_idx]:
                continue

            iou = compute_iou(det_xyxy, gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold:
            tp[i] = 1
            gt_matched[best_gt_idx] = True
        else:
            fp[i] = 1

    # 累积 TP/FP
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)

    recall = tp_cumsum / n_gt
    precision = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, np.finfo(np.float64).eps)

    # 计算 AP
    ap = compute_ap_voc11(recall, precision)

    return {
        "ap": ap,
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "tp": int(tp.sum()),
        "fp": int(fp.sum()),
        "n_gt": n_gt,
    }


def evaluate_all(detections_file, iou_threshold=0.5, image_list_file=None):
    """
    评估所有类别的检测结果

    Args:
        detections_file: 检测结果 JSON 文件路径
        iou_threshold: IoU 阈值
        image_list_file: test 图片列表
    """
    print("=" * 70)
    print("Faster R-CNN 评估 (PASCAL VOC 2007)")
    print(f"IoU 阈值: {iou_threshold}")
    print("=" * 70)

    # 加载数据
    with open(detections_file, "r", encoding="utf-8") as f:
        detections = json.load(f)

    gt = load_ground_truth(image_list_file)
    if gt is None:
        return

    # 逐类评估
    results = {}
    total_tp, total_fp, total_gt = 0, 0, 0

    print(f"\n{'类别':<20} {'AP (%)':<10} {'论文 AP (%)':<12} {'差异':<10} {'TP':<8} {'FP':<8} {'GT':<8}")
    print("-" * 76)

    aps = []
    for cls_name in VOC_CLASSES:
        cls_detections = detections.get(cls_name, [])
        cls_gt = gt.get(cls_name, [])

        result = evaluate_detections(cls_detections, cls_gt, iou_threshold, cls_name)
        ap = result["ap"]
        aps.append(ap)
        total_tp += result["tp"]
        total_fp += result["fp"]
        total_gt += result["n_gt"]

        paper_ap = PAPER_TABLE6.get(cls_name, 0)
        diff = ap - paper_ap

        paper_str = f"{paper_ap:.1f}%" if paper_ap > 0 else "N/A"
        diff_str = f"+{diff:.1f}%" if diff >= 0 else f"{diff:.1f}%"

        print(f"{cls_name:<20} {ap*100:<10.1f}% {paper_str:<12} {diff_str:<10} "
              f"{result['tp']:<8} {result['fp']:<8} {result['n_gt']:<8}")

        results[cls_name] = result

    # 汇总
    mAP = np.mean(aps)
    mAP_paper = PAPER_MAP / 100.0

    print("-" * 76)
    print(f"{'mAP':<20} {mAP*100:<10.1f}% {PAPER_MAP:<12.1f}% {mAP*100-PAPER_MAP:<+10.1f}% "
          f"{total_tp:<8} {total_fp:<8} {total_gt:<8}")
    print("\n" + "=" * 70)

    # 与论文对比分析
    print("\n论文 Table 3 对比分析:")
    print(f"  论文 mAP (VGG-16, RPN共享, 300 proposals):  {PAPER_MAP}%")
    print(f"  本实验 mAP (ResNet-50 FPN, TorchVision):     {mAP*100:.1f}%")

    if mAP * 100 >= PAPER_MAP:
        print(f"  结论: 本实验 mAP 高于论文基准 (+{mAP*100-PAPER_MAP:.1f}%)")
        print(f"  原因: ResNet-50 + FPN 骨干网络强于原始 VGG-16")
    else:
        print(f"  结论: 本实验 mAP 低于论文基准 ({mAP*100-PAPER_MAP:.1f}%)")
        print(f"  可能原因: 未在 VOC 上微调, COCO预训练直接评估")

    # 保存评估结果
    os.makedirs(EVAL_OUTPUT, exist_ok=True)

    eval_data = {
        "config": {
            "dataset": "PASCAL VOC 2007 test",
            "iou_threshold": iou_threshold,
            "model": "fasterrcnn_resnet50_fpn (TorchVision)",
            "pretrained": "COCO",
        },
        "summary": {
            "mAP": round(mAP * 100, 2),
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_gt": total_gt,
        },
        "per_class": {
            cls_name: {
                "ap": round(results[cls_name]["ap"] * 100, 2),
                "paper_ap": PAPER_TABLE6.get(cls_name, 0),
                "tp": results[cls_name]["tp"],
                "fp": results[cls_name]["fp"],
                "n_gt": results[cls_name]["n_gt"],
            }
            for cls_name in VOC_CLASSES
        },
    }

    result_file = EVAL_OUTPUT / "evaluation_results.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2, ensure_ascii=False)
    print(f"\n评估结果已保存: {result_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Faster R-CNN VOC 评估")
    parser.add_argument(
        "--results", type=str,
        default="output/detections/voc2007_test_detections.json",
        help="检测结果 JSON 文件路径"
    )
    parser.add_argument(
        "--iou", type=float, default=0.5,
        help="IoU 阈值 (默认 0.5)"
    )
    parser.add_argument(
        "--test_list", type=str, default=None,
        help="test 图片列表路径"
    )
    args = parser.parse_args()

    if not Path(args.results).exists():
        print(f"[错误] 检测结果文件不存在: {args.results}")
        print("请先运行推理: python faster_rcnn_verify.py --mode batch")
        return

    evaluate_all(args.results, args.iou, args.test_list)


if __name__ == "__main__":
    main()
