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
    "seven523.desktop",
    "seven523.web",
    "seven523.web.cli",
    "seven523.web.profile",
    "seven523.web.replay",
    "seven523.web.server",
    "seven523.web.table",
    "seven523.web.view",
    "seven523.placement",
    "seven523.placement.fast_rank",
]

# Collect pywebview runtime assets (e.g. WebView2Loader.dll on Windows).
_non_target_wv = {
    "webview.__pyinstaller",
    "webview.platforms.android",
    "webview.platforms.cef",
    "webview.platforms.mshtml",
}
if sys.platform == "win32":
    _non_target_wv |= {
        "webview.platforms.cocoa",
        "webview.platforms.gtk",
        "webview.platforms.qt",
    }
else:
    _non_target_wv |= {
        "webview.platforms.winforms",
        "webview.platforms.edgechromium",
    }

try:
    wv_datas, wv_bins, wv_hidden = collect_all("webview")
    datas += wv_datas
    binaries += wv_bins
    hiddenimports += [
        m for m in wv_hidden if not any(m == p or m.startswith(p + ".") for p in _non_target_wv)
    ]
except Exception:
    pass

# Exclude heavy training/dev packages, unused stdlib/NumPy submodules, and
# non-target pywebview backends so the installer and app stay compact.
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
    "openskill",
    "gymnasium",
    "cloudpickle",
    "farama_notifications",
    "numpy.testing",
    "numpy.f2py",
    "numpy.distutils",
    "numpy.doc",
    "unittest",
    "pydoc",
    "doctest",
    "test",
    "idlelib",
    "ensurepip",
    "venv",
    "sqlite3",
    "xmlrpc",
    "ftplib",
    "imaplib",
    "poplib",
    "smtplib",
    "telnetlib",
    "curses",
    "lib2to3",
    "webview.__pyinstaller",
    "webview.platforms.android",
    "webview.platforms.cef",
    "webview.platforms.mshtml",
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
    "seven523.mcts",
]
if sys.platform == "win32":
    excludes += [
        "webview.platforms.cocoa",
        "webview.platforms.gtk",
        "webview.platforms.qt",
        "gi",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
    ]
else:
    excludes += [
        "webview.platforms.winforms",
        "webview.platforms.edgechromium",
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
