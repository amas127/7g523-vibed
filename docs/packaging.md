# 桌面安装包构建指南（Windows `.exe`）

本仓库提供完整的 **无 PyTorch 轻量桌面打包链路**：

- **界面**：复用 `7g523-web` 牌桌前端 + `pywebview` 原生窗口（Windows 10/11 使用系统内置 Edge WebView2，关窗即退出）。
- **AI 推理**：纯 NumPy 推理运行时（[`src/seven523/npnet.py`](../src/seven523/npnet.py)），不打包 PyTorch / SciPy，安装包压缩后约 **30–50 MB**（随内置模型数量线性增减）。
- **数据隔离**：安装包只读资源位于 `bundle/`；用户对局记录与日志写入 `%LOCALAPPDATA%\7g523`（Linux 为 `~/.local/share/7g523`），安装到 `Program Files` 也不会遇到权限问题。

## 目录结构

```text
packaging/
├── 7g523.spec                 # PyInstaller 打包配置（已排除 torch/scipy/pytest 等）
├── entry.py                   # 冻结可执行文件入口
├── assets/
│   ├── generate_icon.py       # 生成 icon.png / icon.ico 的脚本
│   ├── icon.ico               # Windows 图标（16..256px）
│   └── icon.png
├── bundle/                    # 随安装包发布的只读游戏资源（当前为占位模板）
│   ├── manifest.json          # 发布用对手清单（当前仅含 random 占位）
│   └── models/
│       └── README.md          # 后续接入 .npz 模型的格式说明
├── windows/
│   ├── build.ps1              # Windows 一键构建脚本（PyInstaller + 自检 + Inno Setup）
│   └── installer.iss          # Inno Setup 6 安装包脚本
└── linux/
    └── smoke_build.sh         # Linux 本地冒烟测试脚本
```

## 1. 后续接入 AI 模型（`.pt` → `.npz`）

当前 `packaging/bundle/` 仅保留 `random` 占位配置。定稿 AI 模型后，用导出脚本将任意 `.pt` checkpoint 转为无 PyTorch 依赖的 `.npz` 文件（自动校验与 PyTorch 数值一致）：

```bash
# 在有 torch 的训练环境中导出（--fp16 可将权重体积减半，对策略几乎无损）
uv run --group train python tools/export_npz.py \
    --input runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt \
    --output packaging/bundle/models/master.npz \
    --fp16
```

然后编辑 `packaging/bundle/manifest.json`，在 `levels` 与 `subjects` 中登记模型（路径相对 `packaging/bundle/`，写法为 `ckpt:models/<name>.npz`）；若需启用定级轨迹先验，可一并放入 `packaging/bundle/prior.json`。

## 2. 在 Windows 上构建 `.exe` 安装包

### 前置依赖（Windows 10/11 x64）

1. **Python 3.12**（勾选 Add to PATH）
2. **Inno Setup 6**：<https://jrsoftware.org/isdl.php>（用于把 `dist\7g523\` 打包成单文件 `7g523-Setup-<version>.exe`）

### 一键构建

在仓库根目录打开 PowerShell 运行：

```powershell
.\packaging\windows\build.ps1
```

脚本会自动完成：
1. 创建独立的无 PyTorch 打包虚拟环境 `.venv-pack`
2. 用 `packaging/7g523.spec` 构建 `dist\7g523\7g523.exe`
3. 运行 `dist\7g523\7g523.exe --smoke-test` 验证静态资源、接口与对局启动
4. 调用 Inno Setup 6 生成 `dist\installer\7g523-Setup-<version>.exe`

可选参数：
- `-Version 1.0.0`：指定安装包版本号（默认读取 `pyproject.toml`）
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
- **WebView2 Runtime**：Windows 11 与新版 Windows 10 已预装；若老版本系统缺失，安装程序会给出提示，用户也可通过 `7g523.exe --browser` 以浏览器模式运行。
- **重新生成图标**：若修改了图标风格，运行 `python packaging/assets/generate_icon.py` 即可更新 `icon.png` / `icon.ico`。
