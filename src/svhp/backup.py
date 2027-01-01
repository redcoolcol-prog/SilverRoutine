"""本地用户数据（data/）一键 ZIP 备份与安全还原（纯标准库，严防路径穿越）。

备份范围：data/ 目录下的 JSON / JSONL 配置、日常进度、行动卷宗账本、雷达进度、
外部历练副本覆盖表及各玩法专属配置（默认跳过体积较大的 logs/ 与历史还原快照）。
"""

from __future__ import annotations

import json
import logging
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from svhp import __version__

log = logging.getLogger("svhp")

BACKUP_META_NAME = "svhp_backup_meta.json"
BACKUP_FORMAT_VERSION = 1
_ALLOWED_EXTS = frozenset({".json", ".jsonl"})
_LOG_EXTS = frozenset({".log", ".txt"})
_SENSITIVE_EXCLUDES = frozenset({"notifier.json"})
_MAX_SINGLE_FILE_BYTES = 32 * 1024 * 1024  # 单文件上限 32 MB，防异常超大文件撑爆备份


@dataclass(frozen=True)
class BackupResult:
    """导出备份结果。"""

    zip_path: Path
    files: tuple[str, ...]
    total_bytes: int


@dataclass(frozen=True)
class BackupInspectResult:
    """备份包只读预检结果。"""

    valid: bool
    files: tuple[str, ...] = ()
    app_version: str = ""
    created_at: str = ""
    error: str = ""


@dataclass(frozen=True)
class RestoreResult:
    """还原备份结果。"""

    restored_files: tuple[str, ...]
    snapshot_dir: Path | None = None


def _normalize_arc_rel(arc_name: str, *, allow_logs: bool = False) -> Path | None:
    """严格校验 ZIP 内部相对路径：防 Zip Slip 路径穿越、绝对路径与非法扩展名。"""
    raw = str(arc_name or "").replace("\\", "/").strip()
    if not raw or raw.endswith("/") or raw.startswith("/") or ":" in raw:
        return None
    parts = [p for p in raw.split("/") if p]
    if not parts:
        return None
    for part in parts:
        if part in (".", "..") or part.startswith(".restore_bak_"):
            return None
    rel = Path(*parts)
    if rel.name == BACKUP_META_NAME:
        return None
    ext = rel.suffix.lower()
    allowed = (_ALLOWED_EXTS | _LOG_EXTS) if allow_logs else _ALLOWED_EXTS
    if ext not in allowed:
        return None
    return rel


def collect_backup_files(
    data_dir: Path,
    *,
    include_logs: bool = False,
    include_sensitive: bool = False,
) -> list[tuple[Path, str]]:
    """收集 data/ 目录下可备份的相对路径文件列表（默认排除 logs/ 与 notifier.json 等敏感密钥文件）。"""
    root = Path(data_dir)
    if not root.is_dir():
        return []
    found: list[tuple[Path, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            rel = path.relative_to(root)
        except ValueError:
            continue
        parts = rel.parts
        if not parts:
            continue
        if any(p.startswith(".restore_bak_") for p in parts):
            continue
        if not include_logs and parts[0].lower() == "logs":
            continue
        if not include_sensitive and rel.name.lower() in _SENSITIVE_EXCLUDES:
            continue
        arc_name = rel.as_posix()
        if _normalize_arc_rel(arc_name, allow_logs=include_logs) is None:
            continue
        try:
            if path.stat().st_size > _MAX_SINGLE_FILE_BYTES:
                continue
        except OSError:
            continue
        found.append((path, arc_name))
    return found


def export_data_backup(
    data_dir: Path,
    zip_path: Path,
    *,
    app_version: str = __version__,
    include_logs: bool = False,
    include_sensitive: bool = False,
) -> BackupResult:
    """将 data/ 配置与进度打包为标准 ZIP 备份文件，并附带脱敏元信息（默认不包含远程推送密钥）。"""
    root = Path(data_dir)
    out = Path(zip_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    items = collect_backup_files(root, include_logs=include_logs, include_sensitive=include_sensitive)

    arc_names: list[str] = []
    total_bytes = 0
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path, arc_name in items:
            zf.write(file_path, arcname=arc_name)
            arc_names.append(arc_name)
            try:
                total_bytes += file_path.stat().st_size
            except OSError:
                pass
        meta = {
            "format_version": BACKUP_FORMAT_VERSION,
            "app": "SilverRoutine",
            "app_version": str(app_version),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "file_count": len(arc_names),
            "files": arc_names,
        }
        zf.writestr(BACKUP_META_NAME, json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))

    log.info("已导出数据备份 %s（共 %d 个配置文件）。", out.name, len(arc_names))
    return BackupResult(zip_path=out, files=tuple(arc_names), total_bytes=total_bytes)


def inspect_data_backup(zip_path: Path) -> BackupInspectResult:
    """只读预检备份 ZIP：校验压缩包完整性、路径安全性与有效文件清单。"""
    p = Path(zip_path)
    if not p.is_file():
        return BackupInspectResult(valid=False, error="所选备份文件不存在。")
    try:
        with zipfile.ZipFile(p, mode="r") as zf:
            app_ver = ""
            created_at = ""
            if BACKUP_META_NAME in zf.namelist():
                try:
                    meta = json.loads(zf.read(BACKUP_META_NAME).decode("utf-8"))
                    if isinstance(meta, dict):
                        app_ver = str(meta.get("app_version") or "")
                        created_at = str(meta.get("created_at") or "")
                except Exception:
                    pass
            valid_files: list[str] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if info.filename == BACKUP_META_NAME:
                    continue
                rel = _normalize_arc_rel(info.filename, allow_logs=False)
                if rel is None:
                    # 含绝对路径或 .. 穿越的恶意压缩包直接拒绝
                    raw = info.filename.replace("\\", "/")
                    if ".." in raw.split("/") or raw.startswith("/") or ":" in raw:
                        return BackupInspectResult(
                            valid=False,
                            error=f"备份包包含不安全路径（{info.filename}），已拒绝还原。",
                        )
                    continue
                if info.file_size > _MAX_SINGLE_FILE_BYTES:
                    return BackupInspectResult(
                        valid=False,
                        error=f"备份包内文件 {info.filename} 体积异常，已拒绝还原。",
                    )
                valid_files.append(rel.as_posix())
    except zipfile.BadZipFile:
        return BackupInspectResult(valid=False, error="所选文件不是有效的 ZIP 压缩包。")
    except Exception as exc:
        return BackupInspectResult(valid=False, error=f"读取备份包失败：{exc}")

    if not valid_files:
        return BackupInspectResult(valid=False, error="备份包中未包含可还原的配置或进度文件（.json / .jsonl）。")
    return BackupInspectResult(
        valid=True,
        files=tuple(sorted(set(valid_files))),
        app_version=app_ver,
        created_at=created_at,
    )


def restore_data_backup(
    zip_path: Path,
    data_dir: Path,
    *,
    create_safety_snapshot: bool = True,
) -> RestoreResult:
    """将预检通过的 ZIP 备份安全还原到 data/ 目录；覆盖前可选创建本地自救快照。"""
    inspected = inspect_data_backup(zip_path)
    if not inspected.valid:
        raise ValueError(inspected.error or "备份包校验未通过。")

    root = Path(data_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    snapshot_dir: Path | None = None
    if create_safety_snapshot:
        existing = collect_backup_files(root, include_logs=False)
        if existing:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap = root / f".restore_bak_{stamp}"
            snap.mkdir(parents=True, exist_ok=True)
            for src_path, arc_name in existing:
                dst = snap / Path(arc_name)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst)
            snapshot_dir = snap

    restored: list[str] = []
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        for info in zf.infolist():
            if info.is_dir() or info.filename == BACKUP_META_NAME:
                continue
            rel = _normalize_arc_rel(info.filename, allow_logs=False)
            if rel is None:
                continue
            dest = (root / rel).resolve()
            # 二次防线：确认最终解析路径严格位于 data_dir 内
            try:
                dest.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"检测到非法目标路径：{info.filename}") from exc
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info.filename))
            restored.append(rel.as_posix())

    log.info("已从 %s 还原 %d 个数据文件。", Path(zip_path).name, len(restored))
    return RestoreResult(restored_files=tuple(sorted(set(restored))), snapshot_dir=snapshot_dir)
