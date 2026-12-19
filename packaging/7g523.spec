# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the 7鬼523 desktop application (torch-free).

Build from the repository root::

    pyinstaller --clean --noconfirm packaging/7g523.spec

Produces ``dist/7g523/7g523.exe`` (Windows) or ``dist/7g523/7g523`` (Linux/macOS),
which ``packaging/windows/installer.iss`` packages into a single Setup ``.exe``.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parent
ENTRY = ROOT / "packaging" / "entry.py"
ICON = ROOT / "packaging" / "assets" / "icon.ico"

datas: list[tuple[str, str]] = [
    (str(ROOT / "src" / "seven523" / "web" / "static"), "seven523/web/static"),
    (str(ROOT / "packaging" / "bundle"), "bundle"),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "seven523.npnet",
    "seven523.universal",
    "seven523.mcts",
    "seven523.desktop",
    "seven523.web",
    "seven523.web.profile",
    "seven523.placement",
    "seven523.placement.fast_rank",
    "openskill.models.weng_lin.plackett_luce",
]

# Bundle the pre-compiled C99 search library (_fastmcts.dll / .so / .dylib) if present.
_mcts_ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
_mcts_lib = ROOT / "src" / "seven523" / f"_fastmcts{_mcts_ext}"
if _mcts_lib.is_file():
    binaries.append((str(_mcts_lib), "seven523"))

# Collect openskill + its top-level mypyc runtime extension (*__mypyc.<ext>).
try:
    os_datas, os_bins, os_hidden = collect_all("openskill")
    datas += os_datas
    binaries += os_bins
    hiddenimports += os_hidden
    import openskill as _openskill

    _sp_root = Path(_openskill.__file__).resolve().parent.parent
    for _mypyc in _sp_root.glob("*__mypyc*"):
        if _mypyc.is_file():
            binaries.append((str(_mypyc), "."))
            hiddenimports.append(_mypyc.name.split(".", 1)[0])
except Exception:
    pass

# Collect pywebview runtime assets (e.g. WebView2Loader.dll on Windows).
try:
    wv_datas, wv_bins, wv_hidden = collect_all("webview")
    datas += wv_datas
    binaries += wv_bins
    hiddenimports += wv_hidden
except Exception:
    pass

# Exclude heavy training/dev packages so the installer stays compact (~30-50 MB).
excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "scipy",
    "tensorboard",
    "tensorboardX",
    "pytest",
    "matplotlib",
    "PIL",
    "tkinter",
    "_tkinter",
    "IPython",
    "jupyter",
    "notebook",
    "pandas",
    "cv2",
    "seven523.networks",
    "seven523.universal_net",
    "seven523.universal_ppo",
    "seven523.train_universal",
    "seven523.fastenv_nh",
    "seven523.ppo",
    "seven523.train",
    "seven523.fastenv",
    "seven523.bootstrap",
    "seven523.league",
]

a = Analysis(
    [str(ENTRY)],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="7g523",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=(sys.platform != "win32"),
    disable_windowed_traceback=False,
    icon=str(ICON) if ICON.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="7g523",
)
