"""Native desktop launcher for 7鬼523 (``pywebview`` + embedded local server).

This is the entry point used by both ``7g523-desktop`` and the PyInstaller
Windows executable.  Key design points for installed desktop apps:

* **Read-only assets vs. writable user data**: bundle resources (``manifest.json``,
  ``models/*.npz``, optional ``prior.json``) are read from the installation
  directory, while game traces and placement sessions are always written to the
  OS user-data folder (``%LOCALAPPDATA%\\7g523`` on Windows,
  ``~/.local/share/7g523`` on Linux) so installing under ``Program Files``
  never hits permission errors.
* **Ephemeral localhost port**: binds ``127.0.0.1:0`` so multiple instances or
  other local services never collide on port 8765.
* **Windowed-exe safety**: when frozen without a console (``sys.stdout`` /
  ``sys.stderr`` is ``None``), redirects output to ``<data_dir>/desktop.log``
  so stdlib HTTP logging never crashes.
* **Clean lifecycle**: closing the native window shuts down the embedded HTTP
  server and exits cleanly without leaving background processes behind.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
import webbrowser
from collections.abc import Sequence
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

from .web.server import make_handler
from .web.table import TableSession, WebConfig

__all__ = [
    "APP_NAME",
    "APP_TITLE",
    "build_parser",
    "main",
    "resolve_bundle_dir",
    "resolve_data_dir",
    "run_smoke_test",
    "start_embedded_server",
]

APP_NAME = "7g523"
APP_TITLE = "7鬼523"


def is_frozen() -> bool:
    """Whether running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def resolve_bundle_dir(explicit: Path | None = None) -> Path:
    """Locate the read-only bundle directory containing ``manifest.json``."""
    if explicit is not None:
        return explicit.resolve()
    env_override = os.environ.get("SEVEN523_BUNDLE_DIR")
    if env_override:
        return Path(env_override).resolve()
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        for candidate in (
            exe_dir / "bundle",
            Path(getattr(sys, "_MEIPASS", exe_dir)) / "bundle",
            exe_dir,
        ):
            if (candidate / "manifest.json").is_file():
                return candidate
        return exe_dir / "bundle"
    repo_root = Path(__file__).resolve().parents[2]
    dev_bundle = repo_root / "packaging" / "bundle"
    if (dev_bundle / "manifest.json").is_file():
        return dev_bundle
    return Path.cwd().resolve()


def resolve_data_dir(explicit: Path | None = None) -> Path:
    """Locate the writable per-user data directory for traces and logs."""
    if explicit is not None:
        return explicit.resolve()
    env_override = os.environ.get("SEVEN523_DATA_DIR")
    if env_override:
        return Path(env_override).resolve()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        root = Path(base) if base else (Path.home() / "AppData" / "Local")
        return root / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    root = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return root / APP_NAME


def _ensure_stdio(data_dir: Path) -> Any | None:
    """Redirect missing stdio streams (PyInstaller ``console=False`` on Windows)."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "desktop.log"
    handle = log_path.open("a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = handle  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = handle  # type: ignore[assignment]
    return handle


@contextmanager
def _chdir(target: Path) -> Iterator[None]:
    prev = Path.cwd()
    os.chdir(target)
    try:
        yield
    finally:
        os.chdir(prev)


def start_embedded_server(
    table: TableSession,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    timeout: float = 10.0,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start the local HTTP table server on a background thread and wait until ready."""
    httpd = ThreadingHTTPServer((host, port), make_handler(table))
    actual_port = int(httpd.server_address[1])
    url = f"http://{host}:{actual_port}/"
    thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.2},
        name="7g523-http",
        daemon=True,
    )
    thread.start()

    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}api/config", timeout=1.0) as resp:
                if resp.status == 200:
                    return httpd, thread, url
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.05)

    httpd.shutdown()
    httpd.server_close()
    raise RuntimeError(f"embedded server did not become ready at {url}: {last_err}")


def _http_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{url} returned HTTP {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def run_smoke_test(url: str) -> dict[str, Any]:
    """Verify static assets, config/state endpoints, and a start/quit cycle."""
    for asset in ("", "app.css", "app.js"):
        with urllib.request.urlopen(f"{url}{asset}", timeout=5.0) as resp:
            if resp.status != 200 or not resp.read():
                raise RuntimeError(f"asset {asset!r} failed smoke test")
    cfg = _http_json(f"{url}api/config")
    state = _http_json(f"{url}api/state")
    if state.get("phase") != "idle":
        raise RuntimeError(f"expected idle phase, got {state.get('phase')!r}")
    opponents = cfg.get("opponents") or []
    if not opponents:
        raise RuntimeError("bundle manifest exposed zero opponents")
    # Pick the strongest playable opponent (prefers bundled .npz over anchor).
    target = opponents[-1]
    target_id = str(target["id"])
    started = _http_json(
        f"{url}api/start",
        {"mode": "free", "opponent_id": target_id, "seat": 1, "seed": 42},
    )
    if started.get("phase") not in ("human", "round_over"):
        raise RuntimeError(f"unexpected phase after start: {started.get('phase')!r}")
    _http_json(f"{url}api/quit", {})
    return {
        "opponents": [o["id"] for o in opponents],
        "torch": cfg.get("torch"),
        "npnet": cfg.get("npnet"),
        "tested_opponent": target_id,
    }


def _open_native_window(url: str, *, width: int, height: int, debug: bool) -> None:
    import webview  # lazy so --browser / --smoke-test work without pywebview

    webview.create_window(
        APP_TITLE,
        url,
        width=width,
        height=height,
        min_size=(960, 680),
        background_color="#0a241a",
        text_select=False,
    )
    if sys.platform == "win32":
        webview.start(gui="edgechromium", debug=debug)
    else:
        webview.start(debug=debug)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="7g523-desktop",
        description="7鬼523 桌面客户端（内置本地服务 + 原生窗口）",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="只读资源目录（含 manifest.json 与 models/）",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="显式指定 manifest.json 路径（覆盖 --bundle-dir 下的默认文件）",
    )
    parser.add_argument(
        "--prior",
        type=Path,
        default=None,
        help="显式指定轨迹先验 prior.json 路径",
    )
    parser.add_argument(
        "--no-trace-prior",
        action="store_true",
        help="禁用轨迹先验（冷启动）",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="可写用户数据目录（对局记录与日志；默认 OS 用户目录）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="本地服务端口（默认 0 自动分配空闲端口）",
    )
    parser.add_argument("--width", type=int, default=1280, help="窗口初始宽度")
    parser.add_argument("--height", type=int, default=840, help="窗口初始高度")
    parser.add_argument(
        "--browser",
        action="store_true",
        help="改用系统默认浏览器打开（不启动 pywebview 窗口）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="启用 pywebview 开发者工具",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="无头自检：启动服务、校验接口与一局开局/退出后立即退出",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    data_dir = resolve_data_dir(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    log_handle = _ensure_stdio(data_dir)
    try:
        bundle_dir = resolve_bundle_dir(args.bundle_dir)
        manifest = (
            args.manifest.resolve()
            if args.manifest is not None
            else (bundle_dir / "manifest.json")
        )
        if not manifest.is_file():
            print(f"[7g523-desktop] 找不到 manifest.json: {manifest}", file=sys.stderr)
            return 1

        prior: Path | None
        if args.no_trace_prior:
            prior = None
        elif args.prior is not None:
            prior = args.prior.resolve()
        else:
            default_prior = bundle_dir / "prior.json"
            prior = default_prior if default_prior.is_file() else None

        traces_root = data_dir / "traces"
        web_config = WebConfig(
            manifest=manifest,
            prior=prior,
            device="cpu",
            sessions_dir=traces_root / "sessions",
            twins_dir=traces_root / "twins",
            free_traces_dir=traces_root / "web",
        )

        # Chdir to bundle_dir so relative ``ckpt:models/...`` paths in
        # manifest.json work regardless of the shortcut's working directory.
        work_dir = manifest.parent if args.bundle_dir is None and args.manifest is not None else bundle_dir
        with _chdir(work_dir):
            table = TableSession.from_config(web_config)
            httpd, _thread, url = start_embedded_server(table, port=args.port)
            try:
                if args.smoke_test:
                    summary = run_smoke_test(url)
                    print(f"[7g523-desktop] smoke-test ok: {json.dumps(summary, ensure_ascii=False)}")
                    return 0
                if args.browser:
                    print(f"[7g523-desktop] 浏览器模式: {url} (Ctrl-C 退出)")
                    webbrowser.open(url)
                    try:
                        while True:
                            time.sleep(0.5)
                    except KeyboardInterrupt:
                        return 0
                try:
                    _open_native_window(
                        url, width=args.width, height=args.height, debug=args.debug
                    )
                except ImportError as exc:
                    print(
                        f"[7g523-desktop] pywebview 未安装 ({exc})，改用系统浏览器打开：{url}",
                        file=sys.stderr,
                    )
                    webbrowser.open(url)
                    try:
                        while True:
                            time.sleep(0.5)
                    except KeyboardInterrupt:
                        return 0
            finally:
                httpd.shutdown()
                httpd.server_close()
        return 0
    finally:
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
