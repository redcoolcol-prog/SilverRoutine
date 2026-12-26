# -*- mode: python ; coding: utf-8 -*-
"""SilverRoutine v1.0.0 PyInstaller 打包配置（目录模式 dist/SilverRoutine/SilverRoutine.exe）。"""

from __future__ import annotations

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

datas: list[tuple[str, str]] = [
    ("assets/icon/silver_routine.ico", "assets/icon"),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    *collect_submodules("svhp"),
    *collect_submodules("rapidocr"),
]

# RapidOCR 内置模型与 YAML 配置
datas += collect_data_files("rapidocr", include_py_files=False)

# ONNX Runtime 原生 DLL 与子模块
ort_datas, ort_bins, ort_hidden = collect_all("onnxruntime")
datas += ort_datas
binaries += ort_bins
hiddenimports += ort_hidden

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
