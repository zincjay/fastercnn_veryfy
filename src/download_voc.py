"""
PASCAL VOC 数据集下载与准备脚本

下载 VOC 2007 和 VOC 2012 数据集并解压到标准目录结构。
数据集地址：
  - VOC 2007 trainval: http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar
  - VOC 2007 test:     http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar
  - VOC 2012 trainval: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar

用法：
  python download_voc.py             # 下载 VOC 2007 test (最快)
  python download_voc.py --all       # 下载全部 (VOC 2007 + 2012)
  python download_voc.py --year 2007 # 指定年份

目录结构 (下载后):
  data/VOCdevkit/
    VOC2007/
      JPEGImages/     # 图片文件 (.jpg)
      Annotations/    # 标注文件 (.xml)
      ImageSets/Main/ # train.txt, val.txt, trainval.txt, test.txt
    VOC2012/
      JPEGImages/
      Annotations/
      ImageSets/Main/
"""

import os
import sys
import tarfile
import argparse
from pathlib import Path
from urllib.request import urlretrieve


# ============================================================
# 配置
# ============================================================
DATA_DIR = Path("data")
VOCDEVKIT_DIR = DATA_DIR / "VOCdevkit"

# 数据集下载链接
VOC_URLS = {
    "2007_trainval": (
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
        "VOCtrainval_06-Nov-2007.tar",
        "VOCdevkit/VOC2007",
    ),
    "2007_test": (
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
        "VOCtest_06-Nov-2007.tar",
        "VOCdevkit/VOC2007",
    ),
    "2012_trainval": (
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
        "VOCtrainval_11-May-2012.tar",
        "VOCdevkit/VOC2012",
    ),
}

# 数据集大小参考
VOC_SIZE = {
    "2007_trainval": "~430 MB",
    "2007_test": "~430 MB",
    "2012_trainval": "~1.9 GB",
}


def download_file(url, save_path, description=""):
    """下载文件，带进度显示"""
    save_path = Path(save_path)

    def progress_hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100.0 / total_size)
            bar_len = 30
            filled = int(bar_len * percent / 100)
            bar = "=" * filled + ">" + " " * (bar_len - filled - 1)
            sys.stdout.write(f"\r[{bar}] {percent:.1f}% ({downloaded / 1024**2:.1f}/{total_size / 1024**2:.1f} MB)")
            sys.stdout.flush()

    print(f"[下载] {description}")
    print(f"  URL: {url}")
    try:
        urlretrieve(url, save_path, progress_hook)
        print()
        print(f"  已保存: {save_path}")
        return True
    except Exception as e:
        print(f"\n[错误] 下载失败: {e}")
        print("[提示] 如果下载失败，请手动下载后放入 data/ 目录")
        print(f"  手动下载地址: {url}")
        return False


def extract_tar(tar_path, extract_dir):
    """解压 tar 文件"""
    print(f"[解压] {tar_path} -> {extract_dir}")
    try:
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(extract_dir)
        print("  解压完成")
        return True
    except Exception as e:
        print(f"[错误] 解压失败: {e}")
        return False


def create_test_filelist():
    """
    如果没有 test.txt, 从 VOC 标注文件自动创建

    VOC2007 test 集包含 4952 张图片
    图片 ID 范围: 000001 ~ 005000 (但不连续)
    """
    ann_dir = VOCDEVKIT_DIR / "VOC2007" / "Annotations"
    imagesets_dir = VOCDEVKIT_DIR / "VOC2007" / "ImageSets" / "Main"
    os.makedirs(imagesets_dir, exist_ok=True)

    if not ann_dir.exists():
        print("[跳过] Annotations 目录不存在, 无法创建文件列表")
        return

    # 获取所有标注文件对应的图片 ID
    xml_files = sorted(ann_dir.glob("*.xml"))
    image_ids = [f.stem for f in xml_files]

    # 写入 test.txt (所有图片作为测试集)
    test_file = imagesets_dir / "test.txt"
    with open(test_file, "w") as f:
        for img_id in image_ids:
            f.write(f"{img_id}\n")

    print(f"[信息] 已创建 {test_file}, 包含 {len(image_ids)} 张图片")


def download_voc(year="2007", include_trainval=False):
    """下载指定年份的 VOC 数据集"""
    DATA_DIR.mkdir(exist_ok=True)

    keys = []
    if year == "2007":
        keys.append("2007_test")
        if include_trainval:
            keys.append("2007_trainval")
    elif year == "2012":
        keys.append("2012_trainval")
    elif year == "all":
        keys = list(VOC_URLS.keys())

    for key in keys:
        url, filename, _ = VOC_URLS[key]
        tar_path = DATA_DIR / filename

        # 检查是否已下载
        if tar_path.exists():
            print(f"[跳过] {filename} 已存在 (大小: {tar_path.stat().st_size / 1024**2:.1f} MB)")
        else:
            size_hint = VOC_SIZE.get(key, "未知")
            success = download_file(url, tar_path, f"{key} ({size_hint})")
            if not success:
                continue

        # 解压
        extract_tar(tar_path, DATA_DIR)

    # 创建文件列表 (如果没有)
    if not (VOCDEVKIT_DIR / "VOC2007" / "ImageSets" / "Main" / "test.txt").exists():
        create_test_filelist()


def check_dataset():
    """检查数据集完整性"""
    print("\n" + "=" * 60)
    print("数据集完整性检查")
    print("=" * 60)

    checks = {
        "VOC2007 JPEGImages": VOCDEVKIT_DIR / "VOC2007/JPEGImages",
        "VOC2007 Annotations": VOCDEVKIT_DIR / "VOC2007/Annotations",
        "VOC2007 test.txt": VOCDEVKIT_DIR / "VOC2007/ImageSets/Main/test.txt",
    }

    all_ok = True
    for name, path in checks.items():
        if path.exists():
            if path.is_dir():
                count = len(list(path.glob("*")))
                print(f"  [OK] {name} ({count} 项)")
            else:
                print(f"  [OK] {name}")
        else:
            print(f"  [缺失] {name}")
            all_ok = False

    if all_ok:
        print("\n数据集准备完成！可以运行以下命令验证:")
        print("  python faster_rcnn_verify.py --mode batch")
        print("  python evaluate_voc.py")
    else:
        print("\n数据集不完整，请运行:")
        print("  python download_voc.py")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="下载 PASCAL VOC 数据集")
    parser.add_argument(
        "--year", type=str, default="2007",
        choices=["2007", "2012", "all"],
        help="下载年份: 2007 (test only), 2012 (trainval), all (全部)"
    )
    parser.add_argument(
        "--trainval", action="store_true",
        help="同时下载 trainval 集 (用于训练)"
    )
    parser.add_argument(
        "--check", action="store_true",
        help="仅检查数据集完整性"
    )

    args = parser.parse_args()

    if args.check:
        check_dataset()
        return

    print("PASCAL VOC 数据集下载工具")
    print("-" * 40)
    print(f"年份: {args.year}")
    print(f"含训练集: {args.trainval}")
    print(f"存储目录: {DATA_DIR.absolute()}")
    print("-" * 40)

    download_voc(year=args.year, include_trainval=args.trainval)
    check_dataset()


if __name__ == "__main__":
    main()
