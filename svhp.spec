# -*- mode: python ; coding: utf-8 -*-
"""SilverRoutine PyInstaller 打包配置（目录模式 dist/SilverRoutine/SilverRoutine.exe）。

瘦身原则：
- 仅打入实际用到的运行时与推理引擎（ONNX Runtime CPU + RapidOCR + PySide6 Widgets + OpenCV 图像核心）；
- 剔除零引用的巨型组件：OpenCV FFmpeg 视频编解码库（~39MB）、Mesa 软件 OpenGL（~20MB）、
  Pillow AVIF/CMS/Tk 扩展（~7.8MB）、非简体中文 Qt 翻译包（~6.6MB）、冗余 Qt 插件与未用推理后端。
"""

from __future__ import annotations

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

_SKIP_RAPIDOCR_ENGINES = ("paddle", "pytorch", "openvino", "mnn", "tensorrt")
_SKIP_ORT_PACKAGES = ("transformers", "quantization", "tools")

datas: list[tuple[str, str]] = [
    ("assets/icon/silver_routine.ico", "assets/icon"),
    ("src/svhp/activities/hilbert/shop_*.csv", "svhp/activities/hilbert"),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    *collect_submodules("svhp"),
    *collect_submodules(
        "rapidocr",
        filter=lambda name: not any(
            name == f"rapidocr.inference_engine.{eng}" or name.startswith(f"rapidocr.inference_engine.{eng}.")
            for eng in _SKIP_RAPIDOCR_ENGINES
        ),
    ),
]

# RapidOCR 内置模型与 YAML 配置（排除其他推理引擎配置）
datas += [
    item
    for item in collect_data_files("rapidocr", include_py_files=False)
    if not any(
        f"/inference_engine/{eng}" in item[1].replace("\\", "/").lower()
        for eng in _SKIP_RAPIDOCR_ENGINES
    )
]

# ONNX Runtime 核心推理 DLL 与子模块（排除体积庞大的 transformers / quantization / tools）
datas += [
    item
    for item in collect_data_files("onnxruntime", include_py_files=False)
    if not any(
        f"/{pkg}" in item[1].replace("\\", "/").lower()
        for pkg in _SKIP_ORT_PACKAGES
    )
]
binaries += collect_dynamic_libs("onnxruntime")
hiddenimports += collect_submodules(
    "onnxruntime",
    filter=lambda name: not any(
        name == f"onnxruntime.{pkg}" or name.startswith(f"onnxruntime.{pkg}.")
        for pkg in _SKIP_ORT_PACKAGES
    ),
)

# 若当前环境已安装 WGC 后台截屏后端，一并打入
try:
    wgc_datas, wgc_bins, wgc_hidden = collect_all("windows_capture")
    datas += wgc_datas
    binaries += wgc_bins
    hiddenimports += wgc_hidden
except Exception:
    pass

excludes = [
    "pytest",
    "tkinter",
    "unittest",
    "matplotlib",
    "scipy",
    "PIL.AvifImagePlugin",
    "PIL.ImageCms",
    "PIL.ImageTk",
    *(f"onnxruntime.{pkg}" for pkg in _SKIP_ORT_PACKAGES),
    *(f"rapidocr.inference_engine.{eng}" for eng in _SKIP_RAPIDOCR_ENGINES),
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtNetwork",
    "PySide6.QtSvg",
    "PySide6.QtPdf",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
]

a = Analysis(
    ["scripts/gui_entry.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# 二次精准剪枝：移除 hook 自动拉入但本软件绝不调用的巨型原生库、未用 Qt 插件与非中文翻译包
_KEEP_QT_IMAGEFORMATS = {"qico.dll", "qsvg.dll"}
_KEEP_QT_PLATFORMS = {"qwindows.dll"}


def _norm(path_str: str) -> str:
    return path_str.replace("\\", "/").lower()


def _keep_binary(entry: tuple[str, str, str]) -> bool:
    p = _norm(entry[0])
    fname = p.rsplit("/", 1)[-1]
    if "opencv_videoio_ffmpeg" in fname:
        return False
    if fname in ("opengl32sw.dll", "qt6network.dll"):
        return False
    if p.startswith("pil/") and (
        fname.startswith("_avif") or fname.startswith("_imagingcms") or fname.startswith("_imagingtk")
    ):
        return False
    if "/plugins/platforms/" in p and fname not in _KEEP_QT_PLATFORMS:
        return False
    if "/plugins/imageformats/" in p and fname not in _KEEP_QT_IMAGEFORMATS:
        return False
    if "/plugins/generic/" in p:
        return False
    return True


def _keep_data(entry: tuple[str, str, str]) -> bool:
    p = _norm(entry[0])
    fname = p.rsplit("/", 1)[-1]
    if "/translations/" in p and fname.endswith(".qm"):
        return "zh_cn" in fname
    if any(f"onnxruntime/{pkg}/" in p for pkg in _SKIP_ORT_PACKAGES):
        return False
    if any(f"rapidocr/inference_engine/{eng}/" in p for eng in _SKIP_RAPIDOCR_ENGINES):
        return False
    return True


a.binaries = [b for b in a.binaries if _keep_binary(b)]
a.datas = [d for d in a.datas if _keep_data(d)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SilverRoutine",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    uac_admin=True,
    icon="assets/icon/silver_routine.ico",
    version="scripts/version_info.txt",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SilverRoutine",
)
