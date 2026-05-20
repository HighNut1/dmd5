import os
import re
import sys
import glob
import math
import random
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


# ================= 路径动态配置 =================
# 建议将本脚本放在 bio/dataProject/datacheck.py 下运行。
# 如果脚本不在项目目录里，也会尝试从当前工作目录向上自动寻找项目根目录。
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def find_project_root() -> str:
    candidates = []

    # 候选 1：脚本所在目录及其祖先目录
    cur = SCRIPT_DIR
    while True:
        candidates.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    # 候选 2：当前工作目录及其祖先目录
    cur = os.getcwd()
    while True:
        if cur not in candidates:
            candidates.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    for root in candidates:
        processed_dir = os.path.join(root, "data", "processed")
        if os.path.isdir(processed_dir):
            return root

    # 找不到时回退为脚本上一级目录
    return os.path.dirname(SCRIPT_DIR)


PROJECT_ROOT = find_project_root()

DEFAULT_CORE_TRAIN_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004core", "train")
DEFAULT_CORE_TEST_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004core", "test")
DEFAULT_ENHANCED_TRAIN_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004enhance", "train")
DEFAULT_REPORT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "datacheck_reports")
# ===============================================


FILENAME_RE = re.compile(r"^(?P<finger>\d+)_(?P<impression>\d+)(?:_(?P<suffix>orig|aug\d+))?\.bmp$", re.IGNORECASE)


class CheckContext:
    def __init__(self) -> None:
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.infos: List[str] = []

    def ok(self, msg: str) -> None:
        self.infos.append(msg)
        print(f"✅ {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"⚠️  {msg}")

    def error(self, msg: str) -> None:
        self.errors.append(msg)
        print(f"❌ {msg}")


def parse_args() -> Dict[str, str]:
    args = {
        "core_train_dir": DEFAULT_CORE_TRAIN_DIR,
        "core_test_dir": DEFAULT_CORE_TEST_DIR,
        "enhanced_train_dir": DEFAULT_ENHANCED_TRAIN_DIR,
        "report_dir": DEFAULT_REPORT_DIR,
    }

    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        key = argv[i]
        if key == "--core-train" and i + 1 < len(argv):
            args["core_train_dir"] = argv[i + 1]
            i += 2
        elif key == "--core-test" and i + 1 < len(argv):
            args["core_test_dir"] = argv[i + 1]
            i += 2
        elif key == "--enhanced-train" and i + 1 < len(argv):
            args["enhanced_train_dir"] = argv[i + 1]
            i += 2
        elif key == "--report-dir" and i + 1 < len(argv):
            args["report_dir"] = argv[i + 1]
            i += 2
        else:
            print(f"未识别参数: {key}")
            print(
                "用法: python datacheck.py "
                "[--core-train PATH] [--core-test PATH] [--enhanced-train PATH] [--report-dir PATH]"
            )
            sys.exit(2)
    return args


def list_bmps(directory: str) -> List[str]:
    return sorted(glob.glob(os.path.join(directory, "*.bmp")))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_filename(path: str) -> Optional[Dict[str, str]]:
    name = os.path.basename(path)
    m = FILENAME_RE.match(name)
    if not m:
        return None
    return {
        "finger_id": m.group("finger"),
        "impression_id": m.group("impression"),
        "suffix": m.group("suffix") or "",
        "filename": name,
    }


def collect_meta(paths: Sequence[str]) -> Tuple[List[Dict[str, str]], List[str]]:
    records: List[Dict[str, str]] = []
    bad_files: List[str] = []
    for path in paths:
        parsed = parse_filename(path)
        if parsed is None:
            bad_files.append(os.path.basename(path))
            continue
        parsed["path"] = path
        records.append(parsed)
    return records, bad_files


def get_finger_ids(records: Sequence[Dict[str, str]]) -> set:
    return {r["finger_id"] for r in records}


def get_base_sample_id(record: Dict[str, str]) -> str:
    return f"{record['finger_id']}_{record['impression_id']}"


def check_directories_exist(ctx: CheckContext, *dirs: str) -> bool:
    ok = True
    for d in dirs:
        if not os.path.exists(d):
            ctx.error(f"目录不存在: {d}")
            ok = False
        elif not os.path.isdir(d):
            ctx.error(f"路径不是目录: {d}")
            ok = False
    return ok


def check_filename_and_label_stability(
    ctx: CheckContext,
    core_train_paths: Sequence[str],
    core_test_paths: Sequence[str],
    enhanced_train_paths: Sequence[str],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    print("\n================ [1] 文件名与标签解析检查 ================")

    core_train_records, bad_core_train = collect_meta(core_train_paths)
    core_test_records, bad_core_test = collect_meta(core_test_paths)
    enhanced_train_records, bad_enhanced_train = collect_meta(enhanced_train_paths)

    bad_all = {
        "core_train": bad_core_train,
        "core_test": bad_core_test,
        "enhanced_train": bad_enhanced_train,
    }
    has_bad = False
    for split_name, bad_list in bad_all.items():
        if bad_list:
            has_bad = True
            ctx.error(f"{split_name} 中有 {len(bad_list)} 个文件名不符合规范，例如: {bad_list[:10]}")
    if not has_bad:
        ctx.ok("所有 bmp 文件名都符合约定格式：finger_impression[_orig|_augN].bmp")

    # 检查增强数据是否仍能稳定映射到 finger_id
    grouped = defaultdict(list)
    for r in enhanced_train_records:
        grouped[r["finger_id"]].append(r)

    suspicious_suffix = []
    for finger_id, items in grouped.items():
        suffixes = {x["suffix"] for x in items}
        if not suffixes:
            suspicious_suffix.append(finger_id)
    if suspicious_suffix:
        ctx.warn(f"以下指纹 ID 的增强集没有检测到任何 suffix，示例: {suspicious_suffix[:10]}")
    else:
        ctx.ok("增强集文件名的后缀不会影响 finger_id 解析，标签映射逻辑稳定")

    # 打印一部分 finger_id -> label 的模拟映射
    all_ids = sorted(get_finger_ids(enhanced_train_records))
    id_to_label = {finger_id: idx for idx, finger_id in enumerate(all_ids)}
    preview = list(id_to_label.items())[:10]
    print("\n标签映射预览（finger_id -> label）:")
    for finger_id, label in preview:
        print(f"  {finger_id} -> {label}")

    return core_train_records, core_test_records, enhanced_train_records


def check_split_leakage(
    ctx: CheckContext,
    core_train_records: Sequence[Dict[str, str]],
    core_test_records: Sequence[Dict[str, str]],
    enhanced_train_records: Sequence[Dict[str, str]],
) -> None:
    print("\n================ [2] 训练/测试泄漏检查 ================")

    core_train_ids = get_finger_ids(core_train_records)
    core_test_ids = get_finger_ids(core_test_records)
    enhanced_train_ids = get_finger_ids(enhanced_train_records)

    overlap = sorted(core_train_ids & core_test_ids)
    if overlap:
        ctx.error(f"发现 train/test 指纹 ID 重叠，共 {len(overlap)} 个，例如: {overlap[:20]}")
    else:
        ctx.ok("core/train 与 core/test 的 finger_id 完全不重叠，没有明显的数据泄漏")

    if enhanced_train_ids != core_train_ids:
        missing = sorted(core_train_ids - enhanced_train_ids)
        extra = sorted(enhanced_train_ids - core_train_ids)
        if missing:
            ctx.warn(f"enhanced/train 缺少部分 core/train 的 finger_id，例如: {missing[:20]}")
        if extra:
            ctx.warn(f"enhanced/train 多出不在 core/train 中的 finger_id，例如: {extra[:20]}")
    else:
        ctx.ok("enhanced/train 的 finger_id 与 core/train 一致")

    core_train_bases = {get_base_sample_id(r) for r in core_train_records}
    core_test_bases = {get_base_sample_id(r) for r in core_test_records}
    overlap_base = sorted(core_train_bases & core_test_bases)
    if overlap_base:
        ctx.error(f"发现 train/test 样本基名重叠，共 {len(overlap_base)} 个，例如: {overlap_base[:20]}")
    else:
        ctx.ok("core/train 与 core/test 的样本基名也不重叠")


def check_augmentation_policy(
    ctx: CheckContext,
    core_train_records: Sequence[Dict[str, str]],
    core_test_records: Sequence[Dict[str, str]],
    enhanced_train_records: Sequence[Dict[str, str]],
) -> None:
    print("\n================ [3] 增强策略检查 ================")

    core_train_suffix_counter = Counter(r["suffix"] or "<none>" for r in core_train_records)
    core_test_suffix_counter = Counter(r["suffix"] or "<none>" for r in core_test_records)
    enhanced_suffix_counter = Counter(r["suffix"] or "<none>" for r in enhanced_train_records)

    if any(r["suffix"] for r in core_test_records):
        offenders = [r["filename"] for r in core_test_records if r["suffix"]][:10]
        ctx.error(f"core/test 中发现增强后缀文件，测试集被污染，例如: {offenders}")
    else:
        ctx.ok("core/test 中没有 _orig / _augN 文件，测试集未使用增强命名")

    if any(r["suffix"] for r in core_train_records):
        offenders = [r["filename"] for r in core_train_records if r["suffix"]][:10]
        ctx.warn(f"core/train 中出现了增强后缀文件，理论上 core/train 应保持未增强版本，例如: {offenders}")
    else:
        ctx.ok("core/train 保持未增强命名")

    aug_count = sum(1 for r in enhanced_train_records if r["suffix"].startswith("aug"))
    orig_count = sum(1 for r in enhanced_train_records if r["suffix"] == "orig")
    raw_like_count = sum(1 for r in enhanced_train_records if r["suffix"] == "")

    if aug_count == 0:
        ctx.warn("enhanced/train 中没有检测到 _augN 文件，似乎并未真正执行数据增强")
    else:
        ctx.ok(f"enhanced/train 中检测到 {aug_count} 个增强样本")

    if orig_count == 0:
        ctx.warn("enhanced/train 中没有检测到 _orig 文件")
    else:
        ctx.ok(f"enhanced/train 中检测到 {orig_count} 个原图副本 (_orig)")

    if raw_like_count > 0:
        ctx.warn(f"enhanced/train 中有 {raw_like_count} 个文件缺少增强后缀，建议检查命名一致性")

    print("\n后缀统计:")
    print(f"  core/train     : {dict(core_train_suffix_counter)}")
    print(f"  core/test      : {dict(core_test_suffix_counter)}")
    print(f"  enhanced/train : {dict(enhanced_suffix_counter)}")


def check_image_format_and_size(ctx: CheckContext, name: str, paths: Sequence[str]) -> None:
    bad_size: List[str] = []
    bad_mode: List[str] = []
    unreadable: List[str] = []

    for path in paths:
        try:
            img = Image.open(path)
            if img.size != (224, 224):
                bad_size.append(f"{os.path.basename(path)} -> {img.size}")
            if img.mode != "L":
                bad_mode.append(f"{os.path.basename(path)} -> {img.mode}")
        except Exception as e:
            unreadable.append(f"{os.path.basename(path)} -> {e}")

    if unreadable:
        ctx.error(f"{name} 中有 {len(unreadable)} 张图片无法读取，例如: {unreadable[:10]}")
    else:
        ctx.ok(f"{name} 中所有图片均可正常读取")

    if bad_size:
        ctx.error(f"{name} 中有 {len(bad_size)} 张图片尺寸不是 224x224，例如: {bad_size[:10]}")
    else:
        ctx.ok(f"{name} 中所有图片尺寸均为 224x224")

    if bad_mode:
        ctx.warn(f"{name} 中有 {len(bad_mode)} 张图片不是灰度 L 模式，例如: {bad_mode[:10]}")
    else:
        ctx.ok(f"{name} 中所有图片都是灰度图 (L)")


def variance_mask(img_gray: np.ndarray) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    img_float = img_gray.astype(np.float32)
    mu = cv2.blur(img_float, (15, 15))
    mu_sq = cv2.blur(img_float ** 2, (15, 15))
    variance = np.maximum(mu_sq - mu ** 2, 0)
    std_dev = np.sqrt(variance)
    std_norm = cv2.normalize(std_dev, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, mask = cv2.threshold(std_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask, None
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return mask, (x, y, w, h)


def roi_quality_score(img_gray: np.ndarray) -> Dict[str, float]:
    h, w = img_gray.shape
    mask, bbox = variance_mask(img_gray)
    if bbox is None:
        return {
            "has_bbox": 0.0,
            "bbox_area_ratio": 0.0,
            "contour_area_ratio": 0.0,
            "center_offset": 1.0,
            "touch_border": 1.0,
        }

    x, y, bw, bh = bbox
    bbox_area_ratio = (bw * bh) / float(w * h)
    contour_area_ratio = float(np.count_nonzero(mask)) / float(w * h)
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    center_offset = math.sqrt((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2) / math.sqrt((w / 2.0) ** 2 + (h / 2.0) ** 2)
    touch_border = 1.0 if (x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2) else 0.0

    return {
        "has_bbox": 1.0,
        "bbox_area_ratio": bbox_area_ratio,
        "contour_area_ratio": contour_area_ratio,
        "center_offset": center_offset,
        "touch_border": touch_border,
    }


def is_roi_suspicious(metrics: Dict[str, float]) -> bool:
    if metrics["has_bbox"] == 0.0:
        return True
    if metrics["bbox_area_ratio"] < 0.12:
        return True
    if metrics["bbox_area_ratio"] > 0.97:
        return True
    if metrics["contour_area_ratio"] < 0.03:
        return True
    if metrics["center_offset"] > 0.30:
        return True
    if metrics["touch_border"] > 0.5:
        return True
    return False


def save_contact_sheet(
    image_paths: Sequence[str],
    out_path: str,
    title: str,
    max_images: int = 36,
    seed: int = 42,
) -> None:
    if not image_paths:
        return

    rng = random.Random(seed)
    sampled = list(image_paths)
    rng.shuffle(sampled)
    sampled = sampled[:max_images]

    cell_w = 224
    cell_h = 224
    margin = 10
    title_h = 40
    cols = 6
    rows = math.ceil(len(sampled) / cols)
    canvas_w = cols * (cell_w + margin) + margin
    canvas_h = title_h + rows * (cell_h + 30 + margin) + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), title, fill=(20, 20, 20))

    for idx, path in enumerate(sampled):
        row = idx // cols
        col = idx % cols
        x = margin + col * (cell_w + margin)
        y = title_h + row * (cell_h + 30 + margin)

        img = Image.open(path).convert("L").resize((cell_w, cell_h))
        canvas.paste(img.convert("RGB"), (x, y))
        draw.text((x, y + cell_h + 5), os.path.basename(path)[:24], fill=(30, 30, 30))

    canvas.save(out_path)


def check_roi_quality(ctx: CheckContext, name: str, paths: Sequence[str], report_dir: str) -> None:
    print(f"\n================ [4] ROI 质量检查 - {name} ================")

    if not paths:
        ctx.error(f"{name} 没有检测到任何 bmp 图片")
        return

    suspicious: List[Tuple[str, Dict[str, float]]] = []
    metrics_list: List[Dict[str, float]] = []

    for path in paths:
        try:
            img = np.array(Image.open(path).convert("L"))
        except Exception:
            continue
        metrics = roi_quality_score(img)
        metrics_list.append(metrics)
        if is_roi_suspicious(metrics):
            suspicious.append((os.path.basename(path), metrics))

    if not metrics_list:
        ctx.error(f"{name} 无法完成 ROI 质量统计")
        return

    def avg(key: str) -> float:
        return float(np.mean([m[key] for m in metrics_list]))

    print("ROI 统计均值:")
    print(f"  bbox_area_ratio    : {avg('bbox_area_ratio'):.4f}")
    print(f"  contour_area_ratio : {avg('contour_area_ratio'):.4f}")
    print(f"  center_offset      : {avg('center_offset'):.4f}")
    print(f"  touch_border_rate  : {avg('touch_border'):.4f}")

    if suspicious:
        ctx.warn(f"{name} 中发现 {len(suspicious)} 张 ROI 可疑图片，建议人工复查")
        print("可疑样本示例:")
        for fname, m in suspicious[:15]:
            print(
                f"  {fname} | bbox={m['bbox_area_ratio']:.3f}, "
                f"contour={m['contour_area_ratio']:.3f}, "
                f"offset={m['center_offset']:.3f}, border={int(m['touch_border'])}"
            )
    else:
        ctx.ok(f"{name} 没有检测到明显可疑的 ROI 图像")

    # 输出联系人网格图，方便肉眼检查
    sheet_path = os.path.join(report_dir, f"{name.replace('/', '_')}_samples.png")
    save_contact_sheet(paths, sheet_path, f"{name} 样本抽样检查")
    ctx.ok(f"{name} 的抽样拼图已保存到: {sheet_path}")


def write_summary(
    ctx: CheckContext,
    report_dir: str,
    core_train_records: Sequence[Dict[str, str]],
    core_test_records: Sequence[Dict[str, str]],
    enhanced_train_records: Sequence[Dict[str, str]],
) -> str:
    summary_path = os.path.join(report_dir, "datacheck_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("数据检查报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"core/train 图像数: {len(core_train_records)}\n")
        f.write(f"core/test 图像数: {len(core_test_records)}\n")
        f.write(f"enhanced/train 图像数: {len(enhanced_train_records)}\n")
        f.write(f"core/train 指纹类别数: {len(get_finger_ids(core_train_records))}\n")
        f.write(f"core/test 指纹类别数: {len(get_finger_ids(core_test_records))}\n")
        f.write(f"enhanced/train 指纹类别数: {len(get_finger_ids(enhanced_train_records))}\n\n")

        f.write("通过项:\n")
        for item in ctx.infos:
            f.write(f"  [OK] {item}\n")

        f.write("\n警告项:\n")
        if ctx.warnings:
            for item in ctx.warnings:
                f.write(f"  [WARN] {item}\n")
        else:
            f.write("  无\n")

        f.write("\n错误项:\n")
        if ctx.errors:
            for item in ctx.errors:
                f.write(f"  [ERROR] {item}\n")
        else:
            f.write("  无\n")
    return summary_path


def main() -> None:
    args = parse_args()
    core_train_dir = args["core_train_dir"]
    core_test_dir = args["core_test_dir"]
    enhanced_train_dir = args["enhanced_train_dir"]
    report_dir = args["report_dir"]

    print("=" * 70)
    print("FVC2004 数据正确性检查脚本 datacheck.py")
    print("=" * 70)
    print(f"core/train     : {core_train_dir}")
    print(f"core/test      : {core_test_dir}")
    print(f"enhanced/train : {enhanced_train_dir}")
    print(f"report_dir     : {report_dir}")

    ensure_dir(report_dir)
    ctx = CheckContext()

    if not check_directories_exist(ctx, core_train_dir, core_test_dir, enhanced_train_dir):
        print("\n⛔ 目录检查未通过，脚本提前结束。")
        sys.exit(1)

    core_train_paths = list_bmps(core_train_dir)
    core_test_paths = list_bmps(core_test_dir)
    enhanced_train_paths = list_bmps(enhanced_train_dir)

    print("\n基础数量统计:")
    print(f"  core/train     : {len(core_train_paths)}")
    print(f"  core/test      : {len(core_test_paths)}")
    print(f"  enhanced/train : {len(enhanced_train_paths)}")

    if not core_train_paths or not core_test_paths or not enhanced_train_paths:
        ctx.error("至少有一个目录中没有 bmp 文件，无法继续检查")
        sys.exit(1)

    core_train_records, core_test_records, enhanced_train_records = check_filename_and_label_stability(
        ctx, core_train_paths, core_test_paths, enhanced_train_paths
    )

    check_split_leakage(ctx, core_train_records, core_test_records, enhanced_train_records)
    check_augmentation_policy(ctx, core_train_records, core_test_records, enhanced_train_records)

    print("\n================ [4-补充] 图像格式与尺寸检查 ================")
    check_image_format_and_size(ctx, "core/train", core_train_paths)
    check_image_format_and_size(ctx, "core/test", core_test_paths)
    check_image_format_and_size(ctx, "enhanced/train", enhanced_train_paths)

    check_roi_quality(ctx, "core_train", core_train_paths, report_dir)
    check_roi_quality(ctx, "core_test", core_test_paths, report_dir)

    summary_path = write_summary(
        ctx,
        report_dir,
        core_train_records,
        core_test_records,
        enhanced_train_records,
    )

    print("\n================ 最终结论 ================")
    print(f"通过项数量 : {len(ctx.infos)}")
    print(f"警告项数量 : {len(ctx.warnings)}")
    print(f"错误项数量 : {len(ctx.errors)}")
    print(f"汇总报告   : {summary_path}")

    if ctx.errors:
        print("\n⛔ 数据检查未通过，请先修复错误项。")
        sys.exit(1)
    elif ctx.warnings:
        print("\n⚠️  数据检查基本通过，但仍有警告项，建议人工复查抽样拼图。")
        sys.exit(0)
    else:
        print("\n🎉 数据检查全部通过：没有泄漏，标签稳定，测试集未增强，ROI 基本合理。")
        sys.exit(0)


if __name__ == "__main__":
    main()
