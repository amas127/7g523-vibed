# 人机对战手册

本页介绍 `7g523` 的全部游玩方式：

1. **网页版与桌面客户端（推荐）**：`7g523-web` / `7g523-desktop`，内置 6 档纯 NumPy 通用 `(N, H)` AI 模型，**无需安装 PyTorch**。
2. **终端人机对战**：`7g523-play`（适合命令行对局与 trace 回放校验）。
3. **命令行定级工具（研究向）**：`7g523-elo`（独立 10 局 CLI 定级会话）。

> **退役说明**：`deal-twin` 对比模式、非通用旧 `2×7` 模型与网页端「经典定级」（`mode="placement"`）已从 Web / Desktop 端移除；`POST /api/start` 传入 `mode: "placement"` 或 `mode: "twin"` 会显式返回 HTTP 400（`unknown mode`）。独立的 `src/seven523/placement/` 库与 `7g523-elo` CLI 仍保留用于研究。

---

## 1. 网页版与桌面牌桌（`7g523-web` / `7g523-desktop`）

```bash
uv run 7g523-web                 # 启动本地服务（默认 http://127.0.0.1:8765/）
uv run 7g523-web --open          # 启动后自动打开浏览器
uv run 7g523-desktop             # 原生桌面窗口（pywebview + 内置本地服务）
uv run 7g523-desktop --browser   # 桌面启动器回退至系统浏览器
```

常用参数：
- `--manifest PATH`：指定模型清单（默认 `packaging/bundle/manifest.json`）
- `--prior PATH` / `--no-trace-prior`：指定或关闭轨迹先验
- `--port PORT`：指定端口（桌面端默认 `0` 自动分配空闲端口）
- `--data-dir DIR`（桌面端）：指定用户数据目录（存档、账号、Trace、日志）
- `--smoke-test`（桌面端）：运行无头自检（静态资源、2×7、4×9、排位、本地账号）

### 1.1 内置 6 档通用 AI 天梯

全部 6 档对手均为 **纯 NumPy fp16 量化通用 `(N, H)` 模型**（`packaging/bundle/models/*.npz`，单档约 `4.0 MiB`，不导出 `random` 锚点）。强度为 `2×7` 联合 Probit-MLE 标定值（16,800 局换座 CRN，内部参考锚 `random=0.0`、`F1_40m=265.35`）：

| 界面名称 | ID | `μ` (2×7) | 权重文件 |
|---|---|---:|---|
| `Lv.1 入门` | `lv1` | 83.0 | `models/univ_131k.npz` |
| `Lv.2 进阶` | `lv2` | 160.7 | `models/univ_393k.npz` |
| `Lv.3 高手` | `lv3` | 218.0 | `models/univ_3m.npz` |
| `Lv.4 精英` | `lv4` | 251.6 | `models/univ_26m.npz` |
| `Lv.5 大师` | `lv5` | 265.3 | `models/univ_98m.npz` |
| `Lv.6 万象宗师` | `lv6` | 274.6 | `models/univ_core_final_150m.npz` |

### 1.2 自由对战

- 支持自由选择 **玩家人数（2–4 人）**、**每人手牌（5–9 张）** 与 **你的座位（随机 / 0..N-1 号位）**，所有 AI 座位均由所选通用模型驱动。
- **高级选项**（默认折叠）：
  - **AI 局势参考**（默认关闭）：
    - `2 人局`：显示预估终局分差与你的胜率（正分差 = 你领先）。
    - `3–4 人局`：按通用价值头校准显示预估终局得分、预估名次与夺冠概率（均势基准为 `1/N`，例如 4 人局为 `25%`）。
  - **发牌种子**：可选整数，用于复现同一副牌。
- 每局结算后自动写入可回放 trace（网页端位于 `traces/free/`，桌面端位于 `<data_dir>/traces/free/`），可在「对局详情」中查看种子、步数与回放路径。

### 1.3 排位赛（Just Rank）

- **随打随停、单局即排**：无固定 `4 / 6 / 10` 局数束缚，每次直接开一局，系统根据胜负与连续分差（`soft_outcome`）实时更新排位分并自动匹配下一位合适难度的对手。
- **自动存档与跨登录续打**：每局结束**立即**将 `μ`、`σ`、置信区间、上次对手与最近软分写入当前账号档案（`current_rank`），随时退出或切换账号，下次登录直接从当前段位继续冲分。
- 打开「排位赛」页即大字号展示当前段位徽章、排位分 `μ ± CI`、距下一段位分差进度条、排位局数、历史峰值与当前连胜。
- 高级选项可切换 **继续冲分 / 重新定级**、**轨迹先验** 与 **随机种子**。

**7 个排位段位（`src/seven523/placement/fast_rank.py`）：**

| 段位 | 图标 | 标识 | 分数区间 (`μ`) |
|---|---|---|---|
| **青铜新秀** | 🥉 | `bronze` | `< 80` |
| **白银牌手** | 🥈 | `silver` | `80 – 130` |
| **黄金棋士** | 🥇 | `gold` | `130 – 180` |
| **铂金高手** | 💎 | `platinum` | `180 – 220` |
| **钻石大师** | 👑 | `diamond` | `220 – 245` |
| **至尊宗师** | 🔥 | `master` | `245 – 260` |
| **传说牌圣** | ⚡ | `legend` | `≥ 260` |

### 1.4 本地账号与荣誉殿堂

- 点击右上角 **`登录 / 注册`** 创建本地账号：支持用户名（2–24 字符）与**可选密码**（PBKDF2-SHA256 哈希存储，留空可免密登录）。
- 注册时可勾选导入当前游客的排位分、战绩、Trace 统计与成就；各账号数据按 `accounts/<slug>.json` 独立隔离。
- **荣誉殿堂**提供 3 个标签页：
  - **成就徽章**（共 **12** 枚）
  - **生涯记录**（跨账号共享的排位荣誉墙，展示所有本地账号与游客点击「记录生涯」保存的排位里程碑）
  - **对局统计**（按牌桌人数 `2人局 / 3人局 / 4人局` 汇总总战绩与均分，点击行可展开查看各档对手细分战绩 + 最近 20 局精简战绩表，支持点击「回放」进入交互式复盘，支持明牌切换、逐手/逐墩跳转与自动播放）

**12 枚成就徽章（`src/seven523/web/profile.py`）：**

| 成就 | 图标 | ID | 解锁条件 |
|---|---|---|---|
| 初露锋芒 | ✨ | `first_win` | 赢得一场对局 |
| 势不可挡 | ⚡ | `streak_10` | 在排位赛中达成 6 连胜 |
| 席卷分牌 | 💰 | `high_score_100` | 对阵 Lv.4 及以上对手单局得分 100 分 |
| 一锤定音 | 🔨 | `decisive_blow` | 在排位赛中对阵 Lv.4 及以上对手时，在自己 0 分的情况下单墩斩获超过 50 分 |
| 狂轰乱炸 | 💣 | `bomb_barrage` | 单局打出至少 4 次小/大炸弹 |
| 绝境翻盘 | ⚔️ | `desperate_comeback` | 在排位赛中对阵 Lv.4 及以上对手时，在自己 0 分且对手 45 分的情况下逆转取胜 |
| 擦肩而过 | 💨 | `missed_big_bomb` | 打出小炸弹后，补牌摸到第 4 张同点数牌 |
| 满载撬底 | ⛏️ | `big_dig` | 对阵 Lv.4 及以上对手，通过撬底单次收走 ≥ 30 分 |
| 谁是老大 | 💥 | `counter_bomb` | 对阵 Lv.4 及以上对手时，用更大的大炸弹反压对手的大炸弹 |
| 弑神者 | 🌟 | `beat_universal_150m` | 在排位赛中击败 Lv.6 万象宗师 |
| 多人称王 | 🎲 | `multiplayer_win` | 在 4 人牌桌击败 Lv.4 及以上对手夺冠 |
| 传说牌圣 | ⚡ | `tier_legend` | 排位等级达到传说牌圣 |

### 1.5 牌桌操作、规则速查与快捷键

- 点击右上角 **`? 规则`**（或按 `?`）打开 4 标签可视化规则弹窗：**牌力与计分**、**牌型与压牌**（含循环顺子 / 三连对 / 炸弹扑克牌示例）、**流程与撬底**、**操作与快捷键**。
- 右侧**记牌器**仅根据公开信息（自己手牌 + 已出牌 + 开局亮牌）统计各点数未见张数与剩余分牌。
- **快捷键**：

| 按键 / 操作 | 功能 |
|---|---|
| 单击手牌 | 选牌组型 / 筛选包含该牌的合法牌型 |
| 双击手牌 | 快速单张出牌 |
| `1`–`9` | 快速打出对应编号的合法牌型 |
| `P` / `0` | 过牌（Pass） |
| `Enter` / `Space` | 打出已选中的手牌 |
| `Esc` | 清空选牌 / 关闭弹窗 |
| `S` | 切换手牌排序（自然序 `3→2` / 大小序） |
| `C` | 展开 / 收起完整记牌器 |
| `L` | 展开 / 收起出牌日志 |
| `?` | 打开 / 关闭规则速查 |

---

## 2. 终端人机对战（`7g523-play`）

```bash
uv run 7g523-play                        # 默认对手 RandomBot
uv run 7g523-play --opponent random      # 同上
uv run --group train 7g523-play \
    --checkpoint runs/<run>/agent.pt \
    --seat 1 --rounds 3 --sample         # 使用 PyTorch .pt 模型对战
uv run 7g523-play --replay <trace.json>  # 回放并逐步校验引擎
```

- 局中输入 `h` 查看帮助、`q` 退出；`--seat` 选座位，`--rounds` 连打多局，`--seed` 固定发牌，`--save-trace` 保存轨迹。
- 使用 `.npz` 模型时无需 `--group train`。

---

## 3. 命令行定级工具（`7g523-elo`，研究向）

```bash
uv run --group train 7g523-elo
# 非交互冒烟（脚本当真人）：
uv run --group train 7g523-elo --simulate random --games 10 --seed 0
```

- 默认读取 `traces/pool10/manifest.json` 与 `artifacts/human-elo/prior.json`（先验 v2/R1），产物写入 `traces/ranked/<session-id>/`（`session.json`、`rungs.json`、`report.json` 及每局 trace）。
- `--games` 控制局数，`--stop-ci 50 --min-games 8` 可提前停止；跨 `rules_id` 的旧 manifest 会被门禁拒绝（[ADR-0013](./adr/0013-drift-free-rating-channel.md)）。
- 研究背景与历史实验见 [`experiments/human-elo-10-games-research.md`](./experiments/human-elo-10-games-research.md) 与 [`experiments/prior-v2-confirmation.md`](./experiments/prior-v2-confirmation.md)。
