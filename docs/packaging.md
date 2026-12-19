# 桌面安装包构建指南（Windows `.exe` / Linux）

本仓库提供 **无 PyTorch、无 C 编译器的纯 NumPy 轻量桌面打包链路**：

- **界面**：复用 `7g523-web` 牌桌前端 + `pywebview` 原生窗口（Windows 10/11 使用系统内置 Edge WebView2，关窗即退出）。
- **AI 推理**：纯 NumPy 通用 `(N, H)` 推理运行时（[`src/seven523/npnet.py`](../src/seven523/npnet.py)），不打包 PyTorch / SciPy / C99 搜索库。内置 6 档 fp16 量化 `.npz` 通用模型（约 `24 MiB`），支持 `2–4 人 × 5–9 张` 自由对战、单局随打随停排位（Just Rank）、本地账号与 10 枚成就徽章。
- **数据隔离**：安装包只读资源位于 `bundle/`；用户存档（`profile.json`、`accounts.json`、`accounts/<slug>.json`）、对局记录（`traces/`）、WebView2 缓存与日志（`desktop.log`）始终写入 OS 用户数据目录：
  - Windows：`%LOCALAPPDATA%\7g523`
  - Linux：`~/.local/share/7g523`
  - macOS：`~/Library/Application Support/7g523`
- **代理免疫**：桌面启动器对 `127.0.0.1` 回环健康检查与自检显式绕过系统 `HTTP_PROXY` / `HTTPS_PROXY`，避免 Clash / VPN / 企业代理导致启动失败。

## 内置对手清单（`packaging/bundle/`）

全部 6 档对手均为通用 `(N, H)` fp16 `.npz` 模型（`16,800` 局 `2×7` 联合 Probit-MLE 标定，不导出 `random`）：

| 界面显示名称 | 内部 ID | Probit-MLE `μ` | 权重文件 |
|---|---|---:|---|
| `Lv.1 入门` | `lv1` | 83.0 | `models/univ_131k.npz` (~4.0 MiB) |
| `Lv.2 进阶` | `lv2` | 160.7 | `models/univ_393k.npz` (~4.0 MiB) |
| `Lv.3 高手` | `lv3` | 218.0 | `models/univ_3m.npz` (~4.0 MiB) |
| `Lv.4 精英` | `lv4` | 251.6 | `models/univ_26m.npz` (~4.0 MiB) |
| `Lv.5 大师` | `lv5` | 265.3 | `models/univ_98m.npz` (~4.0 MiB) |
| `Lv.6 万象宗师` | `lv6` | 274.6 | `models/univ_core_final_150m.npz` (~4.0 MiB) |

## 目录结构

```text
packaging/
├── 7g523.spec                 # PyInstaller 打包配置（排除 torch/scipy/mcts/pytest 等）
├── entry.py                   # 冻结可执行文件入口
├── assets/
│   ├── generate_icon.py       # 生成 icon.png / icon.ico 的脚本
│   ├── icon.ico               # Windows 图标（16..256px）
│   └── icon.png
├── bundle/                    # 随安装包发布的只读游戏资源（~24 MiB）
│   ├── manifest.json          # 6 档通用 probit-MLE 发布清单
│   ├── prior.json             # 排位轨迹先验
│   └── models/                # 6 个 fp16 纯 NumPy 通用 .npz 权重文件
├── windows/
│   ├── build.ps1              # Windows 一键构建脚本（venv + 清单校验 + PyInstaller + 自检 + Inno Setup）
│   └── installer.iss          # Inno Setup 6 安装包脚本
└── linux/
    └── smoke_build.sh         # Linux 本地构建与自检脚本
```

## 1. 更新或导出通用 AI 模型（`.pt` → `.npz`）

用导出脚本将任意 `.pt` checkpoint 转为无 PyTorch 依赖的 fp16 `.npz` 文件（自动校验与 PyTorch 数值一致）：

```bash
uv run --group train python tools/export_npz.py --fp16 \
    --input <path/to/checkpoint.pt> \
    --output packaging/bundle/models/<name>.npz
```

然后同步更新 `packaging/bundle/manifest.json` 中的 `levels` 与 `subjects`（路径相对 `packaging/bundle/`，写法为 `ckpt:models/<name>.npz`）。

## 2. 在 Windows 上构建 `.exe` 安装包

### 前置依赖（Windows 10/11 x64，仅构建机需要；玩家机器无需安装任何依赖）

1. **Python 3.12**（勾选 Add to PATH）
2. **Inno Setup 6**：<https://jrsoftware.org/isdl.php>（用于把 `dist\7g523\` 打包成单文件 `7g523-Setup-<version>.exe`）

> 不再需要 MinGW / MSVC / Clang C 编译器。

### 一键构建

在仓库根目录打开 PowerShell 运行：

```powershell
.\packaging\windows\build.ps1
```

脚本会自动完成：
1. 创建独立的无 PyTorch 打包虚拟环境 `.venv-pack` 并安装最小运行时依赖（`gymnasium`, `openskill`, `numpy`, `pywebview`, `pyinstaller`）
2. 校验 `packaging\bundle\manifest.json` 中每个 `ckpt:` 模型文件均存在
3. 用 `packaging/7g523.spec` 构建 `dist\7g523\7g523.exe`
4. 运行 `dist\7g523\7g523.exe --smoke-test`（验证静态资源、`/api/config`、`/api/state`、`/api/profile`、`/api/accounts`、`2×7` 与 `4×9` 自由对战、`ranking` 排位及本地账号注册/登出/删除闭环）
5. 调用 Inno Setup 6 生成 `dist\installer\7g523-Setup-<version>.exe`

可选参数：
- `-Version 1.0.0`：指定安装包版本号（默认读取 `pyproject.toml`）
- `-SkipInstaller`：只生成便携目录 `dist\7g523\`，不调用 Inno Setup
- `-SkipVenvInstall`：复用已有 `.venv-pack` 加快二次构建

## 3. 在 Linux 上构建与冒烟测试

```bash
bash packaging/linux/smoke_build.sh
```

构建产物位于 `dist/7g523/7g523`（约 `108 MB`，不含 `torch` / `scipy` Python 包 / `_fastmcts`），并自动运行完整 `--smoke-test`。

也可直接体验桌面启动器（支持 `--browser` 回退到系统浏览器）：

```bash
uv run 7g523-desktop --browser
```

## 4. 发布注意事项

- **Windows SmartScreen**：未进行代码签名的 `.exe` 首次在他人电脑运行时会弹出 SmartScreen 提示（点击“更多信息 → 仍要运行”即可）。正式公开发布前可使用代码签名证书（如 SignTool / Trusted Signing）对 `dist\7g523\7g523.exe` 与 `dist\installer\7g523-Setup-*.exe` 签名。
- **WebView2 Runtime**：Windows 11 与新版 Windows 10 已预装；若精简版镜像或老版本系统缺失，安装程序会给出提示，也可安装 WebView2 或使用 `7g523.exe --browser` 运行。
- **重新生成图标**：若修改了图标风格，运行 `python packaging/assets/generate_icon.py` 即可更新 `icon.png` / `icon.ico`。

## 5. 常见问题与排查记录（Troubleshooting）

### 问题 1：打开软件后只有纯绿屏（`#0a241a`），没有游戏入口

- **原因**：目标 Windows 系统（例如精简版 / LTSC / Minimal Windows 镜像）缺少 **Microsoft Edge WebView2 Runtime**，`pywebview`（`edgechromium`）打开窗口外壳后无法加载内嵌网页，因此只显示窗口底色 `#0a241a`。
- **解决办法**（任选其一）：
  1. **安装 WebView2 Runtime（推荐）**：
     ```powershell
     winget install Microsoft.EdgeWebView2Runtime
     ```
  2. **改用系统浏览器模式（无需 WebView2）**：
     ```powershell
     7g523.exe --browser
     ```
     也可右键桌面快捷方式 → **属性** → 在“目标”末尾追加 ` --browser`。
- **说明**：`desktop.py` 已将 `WEBVIEW2_USER_DATA_FOLDER` 设为 `%LOCALAPPDATA%\7g523\webview`，避免安装到 `Program Files` 等只读目录时缓存无权限写入。

### 问题 2：安装后运行报错 `ModuleNotFoundError: No module named '<hash>__mypyc'`

- **原因**：`openskill` 使用 `mypyc` 编译，会在 `site-packages` 根目录生成顶层扩展 `<hash>__mypyc.cp312-win_amd64.pyd`，PyInstaller 默认只收集 `openskill/` 子目录时会漏掉它。
- **解决**：`packaging/7g523.spec` 已加入 `collect_all("openskill")` 并显式收集 `site-packages/*__mypyc*`；同时 `packaging/windows/build.ps1` 使用 `Start-Process ... -Wait -PassThru` 同步等待无控制台的 `7g523.exe --smoke-test` 并校验真实退出码。

### 问题 3：PowerShell 报错 `The term 'C' is not recognized`

- **原因**：早期 `build.ps1` 中单元素管道结果被 PowerShell 自动解包为字符串，`$IsccCandidates[0]` 取到了盘符首字母 `C`。
- **解决**：已在 `packaging/windows/build.ps1` 中用 `@(...)` 强制包装数组。

### 问题 4：系统开了代理（Clash / VPN）导致启动失败

- **解决**：`src/seven523/desktop.py` 内部已使用 `urllib.request.ProxyHandler({})` 直连 `127.0.0.1`，完全绕过系统 `HTTP_PROXY` / `HTTPS_PROXY`。

### 问题 5：如何查看无控制台桌面版的错误日志

- 打包后的 `7g523.exe`（`console=False`）会将标准输出与报错自动写入：
  - Windows：`%LOCALAPPDATA%\7g523\desktop.log`
  - Linux：`~/.local/share/7g523/desktop.log`
  ```powershell
  Get-Content "$env:LOCALAPPDATA\7g523\desktop.log" -Tail 40
  ```
