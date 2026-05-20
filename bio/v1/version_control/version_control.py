from pathlib import Path
from datetime import datetime


BIO_ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {
    BIO_ROOT / ".venv_rs",
}
OUTPUT_DIR = BIO_ROOT / "results" / "version_control"
OUTPUT_FILE = OUTPUT_DIR / "v1.txt"


def is_excluded(path: Path) -> bool:
    """
    判断某个路径是否位于排除目录中。
    """
    for exclude_dir in EXCLUDE_DIRS:
        try:
            path.relative_to(exclude_dir)
            return True
        except ValueError:
            continue
    return False


def collect_python_files(root: Path) -> list[Path]:
    py_files = []

    for p in root.rglob("*.py"):
        if not p.is_file():
            continue
        if is_excluded(p):
            continue
        py_files.append(p)

    py_files.sort(key=lambda p: str(p.relative_to(root)))
    return py_files


def safe_read_text(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        return f"[读取失败] {type(e).__name__}: {e}"


def build_report(root: Path, py_files: list[Path]) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append("=" * 100)
    lines.append("BIO VERSION CONTROL SNAPSHOT")
    lines.append("=" * 100)
    lines.append(f"生成时间: {now_str}")
    lines.append(f"扫描根目录: {root}")
    lines.append(f"排除目录: {[str(p) for p in EXCLUDE_DIRS]}")
    lines.append(f"Python 文件总数: {len(py_files)}")
    lines.append("")

    for idx, file_path in enumerate(py_files, start=1):
        rel_path = file_path.relative_to(root)
        code = safe_read_text(file_path)

        lines.append("=" * 100)
        lines.append(f"[{idx}] 文件名      : {file_path.name}")
        lines.append(f"[{idx}] 相对路径    : {rel_path}")
        lines.append(f"[{idx}] 绝对路径    : {file_path}")
        lines.append("-" * 100)
        lines.append("源代码开始")
        lines.append("-" * 100)
        lines.append(code)

        if not code.endswith("\n"):
            lines.append("")

        lines.append("-" * 100)
        lines.append("源代码结束")
        lines.append("")

    return "\n".join(lines)


def main():
    if not BIO_ROOT.exists():
        raise FileNotFoundError(f"目录不存在: {BIO_ROOT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"🚀 开始扫描目录: {BIO_ROOT}")
    print(f"⛔ 排除目录: {[str(p) for p in EXCLUDE_DIRS]}")

    py_files = collect_python_files(BIO_ROOT)
    print(f"✅ 共发现 {len(py_files)} 个 Python 文件")

    report_text = build_report(BIO_ROOT, py_files)
    OUTPUT_FILE.write_text(report_text, encoding="utf-8")

    print("🎉 版本快照导出完成！")
    print(f"📝 输出文件: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
