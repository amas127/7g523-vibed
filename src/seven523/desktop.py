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
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

from .policies import Policy, buildable_by_grammar, policy_from_spec
from .rules import DEFAULT_RULES, Rules
from .study import load_manifest
from .web.server import make_handler
from .web.table import TableSession, WebConfig, torch_available

__all__ = [
    "APP_NAME",
    "APP_TITLE",
    "build_csearch_plugin",
    "build_parser",
    "main",
    "resolve_bundle_dir",
    "resolve_data_dir",
    "run_smoke_test",
    "start_embedded_server",
]

APP_NAME = "7g523"
APP_TITLE = "7鬼523"

#: Bypass system HTTP/HTTPS proxies for loopback healthchecks and smoke tests.
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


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


def build_csearch_plugin(
    manifest_path: Path,
) -> tuple[
    Callable[[str, Rules, int, Mapping[str, Any]], Policy] | None,
    dict[str, Any] | None,
    Callable[[str | None], bool] | None,
    dict[str, Any] | None,
]:
    """Build the built-in torch-free C99 search plugin when ``_fastmcts`` loads.

    Returns ``(policy_factory, search_meta, can_build_spec, plugin_block)``.
    When the compiled ``_fastmcts`` shared library is unavailable on this
    machine, returns ``(None, None, None, plugin_block)`` so the desktop app
    gracefully falls back to raw neural opponents.
    """
    from .mcts import ISMCTSConfig, ismcts_policy_from_ckpt, load_mcts_lib

    if load_mcts_lib() is None:
        return (
            None,
            None,
            None,
            {
                "source": "builtin:c_expectimax",
                "error": "_fastmcts native library not available; running raw-only",
                "warnings": [],
            },
        )

    doc = load_manifest(manifest_path)
    pinned_configs: dict[str, dict[str, Any]] = {}
    for subject in doc.get("subjects") or ():
        if not isinstance(subject, Mapping):
            continue
        spec = str(subject.get("spec") or "")
        cfg = subject.get("search_config")
        if spec.startswith("rolloutt:") and isinstance(cfg, Mapping):
            engine = str(cfg.get("engine") or "").strip().lower()
            if engine in ("c_expectimax", "c_ismcts"):
                pinned_configs[spec] = dict(cfg)

    def can_build(spec: str | None) -> bool:
        if not spec:
            return False
        if buildable_by_grammar(spec):
            return True
        if spec in pinned_configs and spec.startswith("rolloutt:"):
            ckpt = spec[len("rolloutt:") :].strip()
            return bool(ckpt and Path(ckpt).is_file())
        return False

    def _cfg_from(raw: Mapping[str, Any], overrides: Mapping[str, Any]) -> ISMCTSConfig:
        engine = str(raw.get("engine") or "c_expectimax").strip().lower()
        trunc_ply = int(overrides.get("trunc_ply", raw.get("trunc_ply", 3)))
        rollout_k = int(overrides.get("rollout_k", raw.get("rollout_k", 128)))
        endgame = bool(int(overrides.get("endgame", raw.get("endgame", 1))))
        return ISMCTSConfig(
            search_mode="rollout" if engine == "c_expectimax" else "mcts",
            num_worlds=rollout_k,
            max_candidates=int(raw.get("max_candidates", 6)),
            trunc_ply=trunc_ply,
            max_rollout_ply=min(int(raw.get("max_rollout_ply", 24)), 32),
            root_turn=bool(int(raw.get("root_turn", 1))),
            opp_branch_mode=int(raw.get("opp_branch_mode", 2)),
            opp_branch_thresh=float(raw.get("opp_branch_thresh", 0.15)),
            terminal_mode=str(raw.get("terminal_mode", "arcsin")),
            leaf_bias=float(raw.get("leaf_bias", 0.09)),
            value_scale=float(raw.get("value_scale", 2.0)),
            prior_weight=float(raw.get("prior_weight", 0.04)),
            use_endgame=endgame,
        )

    def factory(
        spec: str, rules: Rules, seed: int, search: Mapping[str, Any]
    ) -> Policy:
        if spec in ("random", "strongest"):
            return policy_from_spec(spec, rules, seed=seed)
        if spec.startswith("rolloutt:"):
            ckpt = spec[len("rolloutt:") :].strip()
            cfg = _cfg_from(pinned_configs.get(spec, {}), search)
            return ismcts_policy_from_ckpt(ckpt, rules=rules, config=cfg, seed=seed)
        if spec.startswith("ckpt:"):
            ckpt = spec[len("ckpt:") :].strip()
            if rules != DEFAULT_RULES:
                return policy_from_spec(spec, rules, seed=seed)
            if ckpt.lower().endswith(".npz"):
                from .npnet import is_universal_npz

                if is_universal_npz(ckpt):
                    return policy_from_spec(spec, rules, seed=seed)
            elif torch_available():
                from .universal_net import is_universal_checkpoint

                if is_universal_checkpoint(ckpt):
                    return policy_from_spec(spec, rules, seed=seed)
            cfg = _cfg_from({}, search)
            return ismcts_policy_from_ckpt(ckpt, rules=rules, config=cfg, seed=seed)
        return policy_from_spec(spec, rules, seed=seed)

    search_meta: dict[str, Any] = {
        "fast_engine": True,
        "supports_npz": True,
        "max_candidates": 6,
        "max_rollout_ply": 24,
        "label": "C99 Expectimax 搜索 · 空底精确终局求解",
        "note": (
            "内置 C99 加速并行世界搜索（纯 NumPy 推理，无需 PyTorch），"
            "空底后切换精确 alpha-beta 终局求解。"
        ),
        "options": {
            "trunc_ply": {
                "min": 1,
                "max": 12,
                "default": 3,
                "label": "截断 t",
                "note": "展开深度（默认 3）",
            },
            "rollout_k": {
                "min": 8,
                "max": 256,
                "default": 128,
                "label": "K（隐藏世界）",
                "note": "采样世界数（越高越强）",
            },
            "endgame": {
                "min": 0,
                "max": 1,
                "default": 1,
                "label": "终局精确求解",
                "note": "空底后精确 minimax 求解",
            },
        },
        "presets": [
            {"label": "快速 t3·K32", "trunc_ply": 3, "rollout_k": 32},
            {"label": "平衡 t3·K64", "trunc_ply": 3, "rollout_k": 64},
            {"label": "最强 t3·K128", "trunc_ply": 3, "rollout_k": 128},
        ],
    }
    plugin_block: dict[str, Any] = {
        "source": "builtin:c_expectimax",
        "error": None,
        "warnings": [],
    }
    return factory, search_meta, can_build, plugin_block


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
            with _LOCAL_OPENER.open(f"{url}api/config", timeout=1.0) as resp:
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
    with _LOCAL_OPENER.open(req, timeout=5.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{url} returned HTTP {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def run_smoke_test(url: str) -> dict[str, Any]:
    """Verify static assets, APIs, free/4x9/ranking games, and local accounts."""
    for asset in ("", "app.css", "app.js"):
        with _LOCAL_OPENER.open(f"{url}{asset}", timeout=5.0) as resp:
            if resp.status != 200 or not resp.read():
                raise RuntimeError(f"asset {asset!r} failed smoke test")
    cfg = _http_json(f"{url}api/config")
    state = _http_json(f"{url}api/state")
    if state.get("phase") != "idle":
        raise RuntimeError(f"expected idle phase, got {state.get('phase')!r}")
    _http_json(f"{url}api/profile")
    _http_json(f"{url}api/accounts")

    opponents = cfg.get("opponents") or []
    if not opponents:
        raise RuntimeError("bundle manifest exposed zero opponents")
    # Pick the strongest playable opponent (prefers bundled .npz over anchor).
    target = opponents[-1]
    target_id = str(target["id"])

    # 1. Free play 2x7 with live estimate readout
    started = _http_json(
        f"{url}api/start",
        {
            "mode": "free",
            "opponent_id": target_id,
            "seat": 1,
            "seed": 42,
            "estimate": True,
        },
    )
    if started.get("phase") not in ("human", "round_over", "game_over"):
        raise RuntimeError(f"unexpected phase after free start: {started.get('phase')!r}")
    _http_json(f"{url}api/quit", {})

    # 2. Universal multi-player free play (4x9) when supported
    tested_universal_4x9 = False
    if target.get("universal"):
        started_4x9 = _http_json(
            f"{url}api/start",
            {
                "mode": "free",
                "opponent_id": target_id,
                "num_players": 4,
                "hand_size": 9,
                "seat": 0,
                "seed": 43,
                "estimate": True,
            },
        )
        if started_4x9.get("phase") not in ("human", "round_over", "game_over"):
            raise RuntimeError(
                f"unexpected phase after 4x9 start: {started_4x9.get('phase')!r}"
            )
        if started_4x9.get("num_players") != 4 or started_4x9.get("hand_size") != 9:
            raise RuntimeError("4x9 universal table dimensions mismatch")
        _http_json(f"{url}api/quit", {})
        tested_universal_4x9 = True

    # 3. Fast ranking mode
    ranked = _http_json(
        f"{url}api/start",
        {
            "mode": "ranking",
            "preset": "quick",
            "games": 2,
            "use_prior": bool(cfg.get("prior")),
            "seed": 7,
        },
    )
    if ranked.get("phase") not in ("human", "round_over"):
        raise RuntimeError(f"unexpected phase after ranking start: {ranked.get('phase')!r}")
    _http_json(f"{url}api/quit", {})

    # 4. Local account register -> logout -> delete round-trip
    smoke_user = "_smoke_acct"
    smoke_pw = "smoke-pass-123"
    reg = _http_json(
        f"{url}api/account/register",
        {"username": smoke_user, "password": smoke_pw, "import_guest": False},
    )
    if (reg.get("account_state") or {}).get("active_account") != smoke_user:
        raise RuntimeError("account register smoke test failed")
    _http_json(f"{url}api/account/logout", {})
    _http_json(
        f"{url}api/account/delete",
        {"username": smoke_user, "password": smoke_pw},
    )

    return {
        "opponents": [o["id"] for o in opponents],
        "torch": cfg.get("torch"),
        "npnet": cfg.get("npnet"),
        "tested_opponent": target_id,
        "tested_universal_4x9": tested_universal_4x9,
        "tested_ranking": True,
        "tested_accounts": True,
    }


def _show_error_box(title: str, message: str) -> None:
    """Show a native error dialog on Windows when running without a console."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)  # MB_ICONERROR
    except Exception:
        pass


def _open_native_window(
    url: str,
    *,
    width: int,
    height: int,
    debug: bool,
    data_dir: Path | None = None,
    on_closing: Callable[[], Any] | None = None,
) -> None:
    import webview  # lazy so --browser / --smoke-test work without pywebview

    if sys.platform == "win32" and data_dir is not None:
        wv_dir = data_dir / "webview"
        wv_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("WEBVIEW2_USER_DATA_FOLDER", str(wv_dir))

    try:
        webview.settings["ALLOW_DOWNLOADS"] = True
    except Exception:
        pass

    window = webview.create_window(
        APP_TITLE,
        url,
        width=width,
        height=height,
        min_size=(820, 600),
        background_color="#0a241a",
        text_select=False,
    )
    if on_closing is not None:
        def _handle_closing() -> bool:
            try:
                on_closing()
            except Exception:
                import traceback

                traceback.print_exc()
            # pywebview cancels closing if a handler returns False.
            return True

        window.events.closing += _handle_closing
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
    import traceback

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
            msg = f"找不到 manifest.json: {manifest}"
            print(f"[7g523-desktop] {msg}", file=sys.stderr)
            if is_frozen() and not args.smoke_test:
                _show_error_box(APP_TITLE, f"{msg}\n\n日志：{data_dir / 'desktop.log'}")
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

        # Chdir to bundle_dir so relative ``ckpt:models/...`` and
        # ``rolloutt:models/...`` paths in manifest.json work regardless of
        # the shortcut's working directory.
        work_dir = (
            manifest.parent
            if args.bundle_dir is None and args.manifest is not None
            else bundle_dir
        )
        with _chdir(work_dir):
            manifest_doc = load_manifest(manifest)
            has_search_rungs = any(
                isinstance(s, Mapping) and str(s.get("spec") or "").startswith("rolloutt:")
                for s in (manifest_doc.get("subjects") or ())
            )
            if has_search_rungs:
                policy_factory, search_meta, can_build_spec, plugin_block = (
                    build_csearch_plugin(manifest)
                )
            else:
                policy_factory = search_meta = can_build_spec = plugin_block = None
            web_config = WebConfig(
                manifest=manifest,
                prior=prior,
                device="cpu",
                sessions_dir=traces_root / "ranked",
                free_traces_dir=traces_root / "free",
                profile_path=data_dir / "profile.json",
                policy_factory=policy_factory,
                search=search_meta,
                can_build_spec=can_build_spec,
                plugin=plugin_block,
            )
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
                        url,
                        width=args.width,
                        height=args.height,
                        debug=args.debug,
                        data_dir=data_dir,
                        on_closing=lambda: table.close(reason="window_close"),
                    )
                except Exception as exc:  # noqa: BLE001 - fall back to browser
                    print(
                        f"[7g523-desktop] 原生窗口启动失败 ({exc})，改用系统浏览器打开：{url}",
                        file=sys.stderr,
                    )
                    traceback.print_exc()
                    webbrowser.open(url)
                    try:
                        while True:
                            time.sleep(0.5)
                    except KeyboardInterrupt:
                        return 0
            finally:
                table.close(reason="program_exit")
                httpd.shutdown()
                httpd.server_close()
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        if is_frozen() and not args.smoke_test:
            _show_error_box(
                APP_TITLE,
                f"启动失败：{exc}\n\n详细日志：{data_dir / 'desktop.log'}",
            )
        return 1
    finally:
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
