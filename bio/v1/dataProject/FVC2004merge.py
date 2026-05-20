import os
import shutil
import re
import csv

# ================= 路径动态配置 (绝对路径防御机制) =================
# 获取当前脚本所在目录的绝对路径 (即 .../cui/bio/dataProject)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 往上一级，找到项目根目录 (即 .../cui/bio)
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 动态拼接绝对输入和输出路径
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "FVC2004")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "FVC2004merge")
MAPPING_FILE = os.path.join(OUTPUT_DIR, "mapping.csv")
# ===================================================================

def merge_and_rename():
    print(f"🔍 正在扫描的绝对路径: {INPUT_DIR}")
    if not os.path.exists(INPUT_DIR):
        print("❌ 错误: 找不到输入目录，请确认绝对路径是否正确！")
        return

    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    global_finger_counter = 1
    finger_mapping = {} # 字典格式：{(db_name, local_finger_id): global_finger_id}
    mapping_records = []

    # 正则匹配 BMP 格式文件，例如 "1_1.bmp", "101_8.BMP"
    file_pattern = re.compile(r'^(\d+)_(\d+)\.bmp$', re.IGNORECASE)

    found_image_folder = False
    files_checked = 0

    print("路径无误，开始穿透扫描...\n")

    # 遍历指定目录下的所有子目录
    for root, dirs, files in os.walk(INPUT_DIR):
        # 核心过滤逻辑：只关心名为 'image' 的文件夹
        if os.path.basename(root).lower() != 'image':
            continue

        found_image_folder = True
        print(f"📂 找到 image 文件夹: {root}")
        
        # 打印前 3 个文件看看长什么样，方便排查命名格式问题
        if len(files) > 0:
            print(f"   内部包含 {len(files)} 个文件，示例前3个: {files[:3]}")

        # 从路径中提取上级目录名称作为 db_name，例如 "DB1_A"
        db_name = os.path.basename(os.path.dirname(root))

        for file in files:
            files_checked += 1
            match = file_pattern.match(file)
            if match:
                local_finger_id = int(match.group(1))
                impression_id = int(match.group(2))

                # 创建唯一标识键
                unique_key = (db_name, local_finger_id)

                # 分配全局连续的手指 ID
                if unique_key not in finger_mapping:
                    finger_mapping[unique_key] = global_finger_counter
                    global_finger_counter += 1

                global_id = finger_mapping[unique_key]

                # 构造新文件名并复制 (统一存为 .bmp)
                new_filename = f"{global_id:03d}_{impression_id}.bmp"
                src_path = os.path.join(root, file)
                dst_path = os.path.join(OUTPUT_DIR, new_filename)

                shutil.copy2(src_path, dst_path)

                # 记录转换工序
                mapping_records.append({
                    'global_id': global_id,
                    'impression_id': impression_id,
                    'original_db': db_name,
                    'original_filename': file,
                    'new_filename': new_filename
                })

    if not found_image_folder:
        print("\n❌ 错误: 遍历了整个目录，但没有找到任何名为 'image' 的文件夹！")
        return

    # 保存映射关系到 CSV
    if mapping_records:
        keys = mapping_records[0].keys()
        with open(MAPPING_FILE, 'w', newline='', encoding='utf-8') as output_file:
            dict_writer = csv.DictWriter(output_file, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(mapping_records)

        print(f"\n✅ 数据合并与重命名完美收官！")
        print(f"统计信息:")
        print(f" - 共处理 .bmp 图片: {len(mapping_records)} 张")
        print(f" - 生成唯一手指类别: {global_finger_counter - 1} 个")
        print(f" - 存放路径: {OUTPUT_DIR}")
    else:
        print(f"\n⚠️ 找到了 image 文件夹并检查了 {files_checked} 个文件，但没有一个匹配 `数字_数字.bmp` 的格式！")
        print("请检查上面打印的示例文件名，看看原文件究竟长什么样子。")

if __name__ == "__main__":
    merge_and_rename()
