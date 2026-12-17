# 桌面安装包构建指南（Windows `.exe`）

本仓库提供完整的 **无 PyTorch 轻量桌面打包链路**：

- **界面**：复用 `7g523-web` 牌桌前端 + `pywebview` 原生窗口（Windows 10/11 使用系统内置 Edge WebView2，关窗即退出）。
- **AI 推理**：纯 NumPy 推理运行时（[`src/seven523/npnet.py`](../src/seven523/npnet.py)）+ C99 加速并行世界搜索与空底精确终局求解（[`src/seven523/_fastmcts.c`](../src/seven523/_fastmcts.c) / [`src/seven523/mcts.py`](../src/seven523/mcts.py)），不打包 PyTorch / SciPy，全部 8 档内置模型 + 定级先验仅约 **3.8 MB**，安装包压缩后约 **30–50 MB**。
- **数据隔离**：安装包只读资源位于 `bundle/`；用户对局记录与日志写入 `%LOCALAPPDATA%\7g523`（Linux 为 `~/.local/share/7g523`），安装到 `Program Files` 也不会遇到权限问题。

## 内置对手清单（`packaging/bundle/`）

已按当前 active-only probit-MLE 联合拟合（`traces/pool10/manifest.json`）导出全量 `fp16` `.npz` 权重与轨迹先验（`prior.json`）：

| 界面显示名称 | 内部 ID | Probit-MLE μ | 模式 | 权重文件 |
|---|---|---:|---|---|
| `Lv.0 随机` | `lv0` | 0.0 | 脚本基准锚 | — |
| `Lv.1 入门` | `lv1` | 81.6 | 纯 NumPy | `models/lvl1.npz` (103 KiB) |
| `Lv.2 初级` | `lv2` | 108.0 | 纯 NumPy | `models/lvl2.npz` (104 KiB) |
| `Lv.3 中级` | `lv3` | 122.0 | 纯 NumPy | `models/lvl3.npz` (104 KiB) |
| `Lv.4 进阶` | `lv4` | 169.1 | 纯 NumPy | `models/lvl4.npz` (104 KiB) |
| `Lv.5 高手` | `lv5` | 197.9 | 纯 NumPy + outcome 头 | `models/bres221_9M.npz` (37 KiB) |
| `Lv.6 大师` | `lv6` | 265.4 | 纯 NumPy（ActCond h512） | `models/F1_actcond_h512_40m.npz` (3.3 MiB) |
| `Lv.7 地狱` | `lv7` | 272.0 | C99 Expectimax + 精确终局 | 复用 `models/F1_actcond_h512_40m.npz` + `_fastmcts.dll` |

## 目录结构

```text
packaging/
├── 7g523.spec                 # PyInstaller 打包配置（含 _fastmcts.dll，排除 torch/scipy/pytest 等）
├── entry.py                   # 冻结可执行文件入口
├── assets/
│   ├── generate_icon.py       # 生成 icon.png / icon.ico 的脚本
│   ├── icon.ico               # Windows 图标（16..256px）
│   └── icon.png
├── bundle/                    # 随安装包发布的只读游戏资源（总计 ~3.8 MiB）
│   ├── manifest.json          # 8 档 probit-MLE 发布清单
│   ├── prior.json             # 10 局定级轨迹先验
│   └── models/                # 6 个 fp16 纯 NumPy .npz 权重文件
├── windows/
│   ├── build.ps1              # Windows 一键构建脚本（编译 _fastmcts.dll + PyInstaller + 自检 + Inno Setup）
│   └── installer.iss          # Inno Setup 6 安装包脚本
└── linux/
    └── smoke_build.sh         # Linux 本地冒烟测试脚本
```

## 1. 更新或新增 AI 模型（`.pt` → `.npz`）

用导出脚本将任意 `.pt` checkpoint 转为无 PyTorch 依赖的 `.npz` 文件（自动校验与 PyTorch 数值一致）：

```bash
uv run --group train python tools/export_npz.py --fp16 \
    --input runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt \
    --output packaging/bundle/models/F1_actcond_h512_40m.npz
```

然后同步更新 `packaging/bundle/manifest.json` 中的 `levels` 与 `subjects`（路径相对 `packaging/bundle/`，写法为 `ckpt:models/<name>.npz` 或 `rolloutt:models/<name>.npz`）。

## 2. 在 Windows 上构建 `.exe` 安装包

### 前置依赖（Windows 10/11 x64，仅构建机需要；玩家机器无需安装任何依赖）

1. **Python 3.12**（勾选 Add to PATH）
2. **Inno Setup 6**：<https://jrsoftware.org/isdl.php>（用于把 `dist\7g523\` 打包成单文件 `7g523-Setup-<version>.exe`）
3. **C 编译器（启用 `Lv.7 地狱` C99 搜索必需）**：推荐安装自包含 MinGW-w64 GCC：
   ```powershell
   winget install BrechtSanders.WinLibs.POSIX.UCRT
   ```
   （也支持 MSYS2 `gcc`、Visual Studio Build Tools `cl.exe` 或 `clang`；安装后需重开 PowerShell 窗口使 `PATH` 生效）。若未检测到编译器，默认会跳过 `_fastmcts.dll` 并退回 `Lv.0`–`Lv.6`；传入 `-RequireSearch` 可强制要求编译成功。

### 一键构建

在仓库根目录打开 PowerShell 运行：

```powershell
.\packaging\windows\build.ps1 -RequireSearch
```

脚本会自动完成：
1. 创建独立的无 PyTorch 打包虚拟环境 `.venv-pack`
2. 自动编译 `src\seven523\_fastmcts.dll`（C99 加速搜索与精确终局引擎）
3. 用 `packaging/7g523.spec` 构建 `dist\7g523\7g523.exe`
4. 运行 `dist\7g523\7g523.exe --smoke-test` 验证静态资源、接口与最强对手开局
5. 调用 Inno Setup 6 生成 `dist\installer\7g523-Setup-<version>.exe`

可选参数：
- `-Version 1.0.0`：指定安装包版本号（默认读取 `pyproject.toml`）
- `-RequireSearch`：强制要求检测到 C 编译器并编出 `_fastmcts.dll`（确保包含 `Lv.7 地狱`）
- `-SkipInstaller`：只生成便携目录 `dist\7g523\`，不调用 Inno Setup
- `-SkipVenvInstall`：复用已有 `.venv-pack` 加快二次构建

## 3. 在 Linux 上冒烟测试

```bash
bash packaging/linux/smoke_build.sh
```

或直接体验桌面启动器（支持 `--browser` 回退到系统浏览器）：

```bash
uv run 7g523-desktop --browser
```

## 4. 发布注意事项

- **Windows SmartScreen**：未进行代码签名的 `.exe` 首次在他人电脑运行时会弹出 SmartScreen 提示（点击“更多信息 → 仍要运行”即可）。正式公开发布前可对 `dist\7g523\7g523.exe` 与 `dist\installer\7g523-Setup-*.exe` 使用代码签名证书（如 SignTool / Trusted Signing）签名。
- **WebView2 Runtime**：Windows 11 与新版 Windows 10 已预装；若精简版镜像或老版本系统缺失，安装程序会给出提示，也可安装 WebView2 或使用 `7g523.exe --browser` 运行。
- **重新生成图标**：若修改了图标风格，运行 `python packaging/assets/generate_icon.py` 即可更新 `icon.png` / `icon.ico`。

## 5. 常见问题与排查记录（Troubleshooting）

### 问题 1：打开软件后只有纯绿屏（`#0a241a`），没有游戏入口

- **原因**：目标 Windows 系统（例如精简版 / LTSC / Minimal Windows 镜像）缺少 **Microsoft Edge WebView2 Runtime**，`pywebview`（`edgechromium`）打开窗口外壳后无法加载内嵌网页，因此只显示窗口底色 `#0a241a`。
- **解决办法**（任选其一）：
  1. **安装 WebView2 Runtime（推荐）**：从微软官网下载 Evergreen 安装包，或在命令行执行：
     ```powershell
     winget install Microsoft.EdgeWebView2Runtime
     ```
  2. **改用系统浏览器模式（无需 WebView2）**：
     ```powershell
     7g523.exe --browser
     ```
     也可右键桌面快捷方式 → **属性** → 在“目标”末尾追加 ` --browser`。
- **说明**：`desktop.py` 已将 `WEBVIEW2_USER_DATA_FOLDER` 设为 `%LOCALAPPDATA%\7g523\webview`，避免安装到 `Program Files` 等只读目录时 WebView2 缓存无权限写入。

### 问题 2：安装后运行报错 `ModuleNotFoundError: No module named '<hash>__mypyc'`

- **原因**：`openskill` 使用 `mypyc` 编译，会在 `site-packages` 根目录生成顶层扩展 `<hash>__mypyc.cp312-win_amd64.pyd`，PyInstaller 默认只收集 `openskill/` 子目录时会漏掉它。
- **解决**：`packaging/7g523.spec` 已加入 `collect_all("openskill")` 并显式收集 `site-packages/*__mypyc*`；同时 `packaging/windows/build.ps1` 已改用 `Start-Process ... -Wait -PassThru` 同步等待无控制台的 `7g523.exe --smoke-test` 并校验真实退出码。

### 问题 3：构建提示 `No C compiler found`，或安装后缺少 `Lv.7 地狱`

- **原因**：`Lv.7 地狱` 依赖由 `src/seven523/_fastmcts.c` 编译的原生库 `_fastmcts.dll`。构建机无 C 编译器时会自动跳过并仅打包 `Lv.0`–`Lv.6`。
- **解决**：在构建机安装 MinGW-w64（`winget install BrechtSanders.WinLibs.POSIX.UCRT`），重开 PowerShell 后使用 `-RequireSearch` 构建：
  ```powershell
  .\packaging\windows\build.ps1 -SkipVenvInstall -RequireSearch
  ```

### 问题 4：PowerShell 报错 `The term 'C' is not recognized`

- **原因**：早期 `build.ps1` 中单元素管道结果被 PowerShell 自动解包为字符串，`$IsccCandidates[0]` 取到了盘符首字母 `C`。
- **解决**：已在 `packaging/windows/build.ps1` 中用 `@(...)` 强制包装数组。

### 问题 5：如何查看无控制台桌面版的错误日志

- 打包后的 `7g523.exe`（`console=False`）会将标准输出与报错自动写入：
  - Windows：`%LOCALAPPDATA%\7g523\desktop.log`
  - Linux：`~/.local/share/7g523/desktop.log`
  ```powershell
  Get-Content "$env:LOCALAPPDATA\7g523\desktop.log" -Tail 40
  ```
