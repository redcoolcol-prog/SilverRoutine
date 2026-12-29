"""校验项目多处版本号是否一致（供本地发布前与 GitHub Actions 共用）。

检查位置：
  1. src/svhp/__init__.py      -> __version__ = "X.Y.Z"
  2. pyproject.toml            -> [project] version = "X.Y.Z"
  3. scripts/version_info.txt  -> filevers / prodvers / FileVersion / ProductVersion
  4. site/version.json         -> version / tag（若存在）
  5. site/app.js               -> BUILTIN_TAG（若存在）

可选参数：
  --tag vX.Y.Z   额外断言发布标签（去掉前导 v）与代码版本号一致。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_init_version(root: Path = REPO_ROOT) -> str:
    text = (root / "src" / "svhp" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not m:
        raise RuntimeError("未能从 src/svhp/__init__.py 解析 __version__")
    return m.group(1)


def read_pyproject_version(root: Path = REPO_ROOT) -> str:
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    ver = data.get("project", {}).get("version")
    if not isinstance(ver, str) or not ver:
        raise RuntimeError("未能从 pyproject.toml 解析 project.version")
    return ver


def read_win_version_info(root: Path = REPO_ROOT) -> dict[str, str]:
    text = (root / "scripts" / "version_info.txt").read_text(encoding="utf-8")
    results: dict[str, str] = {}
    for key in ("filevers", "prodvers"):
        m = re.search(rf"{key}\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", text)
        if not m:
            raise RuntimeError(f"未能从 scripts/version_info.txt 解析 {key}")
        results[key] = ".".join(m.groups()[:3])
    for key in ("FileVersion", "ProductVersion"):
        m = re.search(rf'StringStruct\(\s*"{key}"\s*,\s*"([^"]+)"\s*\)', text)
        if not m:
            raise RuntimeError(f"未能从 scripts/version_info.txt 解析 {key}")
        parts = m.group(1).split(".")
        results[key] = ".".join(parts[:3])
    return results


def read_site_versions(root: Path = REPO_ROOT) -> dict[str, str]:
    """读取官网静态配置中的版本号（文件不存在时静默跳过）。"""
    results: dict[str, str] = {}
    ver_json = root / "site" / "version.json"
    if ver_json.is_file():
        data = json.loads(ver_json.read_text(encoding="utf-8"))
        v = str(data.get("version") or "").strip()
        t = str(data.get("tag") or "").strip().lstrip("vV")
        if not v:
            raise RuntimeError("未能从 site/version.json 解析 version")
        results["site/version.json:version"] = v
        if t:
            results["site/version.json:tag"] = t
    app_js = root / "site" / "app.js"
    if app_js.is_file():
        text = app_js.read_text(encoding="utf-8")
        m = re.search(r'BUILTIN_TAG\s*=\s*"[vV]?([^"]+)"', text)
        if m:
            results["site/app.js:BUILTIN_TAG"] = m.group(1).strip()
    return results


def verify_versions(root: Path = REPO_ROOT, expected_tag: str | None = None, *, check_site: bool = True) -> str:
    init_ver = read_init_version(root)
    pyproject_ver = read_pyproject_version(root)
    win_vers = read_win_version_info(root)

    mismatches: list[str] = []
    if pyproject_ver != init_ver:
        mismatches.append(f"pyproject.toml ({pyproject_ver}) != __init__.py ({init_ver})")
    for field, val in win_vers.items():
        if val != init_ver:
            mismatches.append(f"scripts/version_info.txt:{field} ({val}) != __init__.py ({init_ver})")
    if check_site:
        for field, val in read_site_versions(root).items():
            if val != init_ver:
                mismatches.append(f"{field} ({val}) != __init__.py ({init_ver})")
    if expected_tag:
        tag_ver = expected_tag.lstrip("vV")
        if tag_ver != init_ver:
            mismatches.append(f"Git tag ({expected_tag} -> {tag_ver}) != __init__.py ({init_ver})")

    if mismatches:
        detail = "\n  - ".join(mismatches)
        raise SystemExit(f"版本号不一致：\n  - {detail}")
    return init_ver


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="校验 SilverRoutine 多处版本号是否一致")
    parser.add_argument("--tag", default=None, help="可选 Git 标签（如 v1.0.0）")
    parser.add_argument("--skip-site", action="store_true", help="跳过 site/ 官网静态版本校验")
    args = parser.parse_args(argv)
    ver = verify_versions(expected_tag=args.tag, check_site=not args.skip_site)
    print(f"版本一致性检查通过：{ver}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
