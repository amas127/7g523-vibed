# 7-Gui-5-2-3 (`7g523`): Quotient-MDP RL, Afterstate Scoring, and Phase-Transition Search

A clean-room research benchmark and full-stack RL + search system for the 54-card Chinese shedding/trick-taking game **7-Gui-5-2-3** (`RULES_REVISION = 3`, `rules_id = 2e36dbea44893696`, `OBS_VERSION = 5`), featuring C99 bitboard vector rollout (`_fastcore.c`) and phase-transition search (`_fastmcts.c`).

> **Current Status & Master Ladder (`Random = 0.0`, 84,400 `revision 3` games, probit-MLE $\beta=100$)**
> - **Flat ResNet Plateau (`bres221_9M`, 11M steps):** `μ = 198.2` (preceded by 30+ pre-registered negative ablations).
> - **Breakthrough RL Recipe (`F1_full_20m` / `F1_actcond_h512_40m`):** `μ = 249.9` at 20M (`+101.2 Elo` vs. `bres221_9M`, 3 seeds) $\to$ **`μ = 265.0`** at 40M, driven by **Quotient-MDP inert sub-action masking** (`--mask-inert-suit`, eliminating `23.0%` spurious PPO clipping) and **Hybrid FiLM + Full-Rank Afterstate Scoring** (`--arch actcond`, `ActionConditionedHead`).
> - **C99 Phase-Transition Search (`search_F1_actcond_h512_40m`):** **`μ = 271.6`** (`+21.0 [+12.7, +29.2]` Elo over raw `F1_40m`, `1,600` paired deals), combining strategy-fusion-free root-committed CRN rollouts (`1.68×` variance reduction) with exact empty-draw $\alpha$-$\beta$ minimax (`500/500` solved, `1.25 ms` median, `0.00` regret).
> - **Manuscript & Theory:** [paper/main.tex](paper/main.tex) | [docs/paper/theory.md](docs/paper/theory.md) | [docs/experiments/paper-master-ladder.md](docs/experiments/paper-master-ladder.md).

## Paper & One-Command Reproduction

```bash
# 1. Synthetic controlled verification (Theorem 1.1–1.3 & Proposition 2.2)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u tools/verify_theory_synthetic.py --out artifacts/paper/e1_synthetic

# 2. Multi-seed E2 ablations (24 runs x 20M steps + 50,400 paired H2H games)
.venv/bin/python -u tools/run_paper_ablations.py --arms all --seeds 1,2,3 --stage all

# 3. E3 search scaling, CRN variance, and 500-state exact minimax audit
.venv/bin/python -u tools/run_paper_search_study.py --part all --out-dir artifacts/paper/e3_search

# 4. E4 (3-player boundary check) & E5 (CRLB + LOLO style-leakage placement)
.venv/bin/python -u tools/run_paper_e4_3p.py --seeds 1,2,3 --total-timesteps 500000 --deals 200 --slots 2
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u tools/run_paper_e5_placement.py --deals-per-level 120

# 5. Unified 84,400-game Master Ladder + deterministic LaTeX figures + PDF build
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u tools/run_paper_master_ladder.py --workers 3 --bootstrap 1000
.venv/bin/python tools/make_paper_figures.py && (cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
```

### Citation

```bibtex
@misc{seven523_2026,
  title  = {Breaking Self-Play Plateaus in Depleting-Stock Card Games via Inert Sub-Action Masking, Afterstate Scoring, and Phase-Transition Search},
  author = {7g523 Contributors},
  year   = {2026},
  note   = {RULES\_REVISION=3 (rules\_id=2e36dbea44893696), OBS\_VERSION=5}
}
```

---

一个 54 张牌的中式跑牌游戏：打满一墩收分、底牌堆补牌、**出空即撬底**结束本局。
本仓库 = 可独立使用的纯规则核心 + Gymnasium 形状的 RL 环境 + PPO 训练/评分/定级/人机对战全链路。

> **当前口径（2026-12 更新）**
> - 规则 **revision 3「出空即撬底」**（`rules_id=2e36dbea44893696`，[ADR-0014](docs/adr/0014-on-empty-digs.md)）。
> - 观测 **v5**（2 家 161 维、3 家 182 维，[ADR-0009](docs/adr/0009-single-observation-and-comparison.md)）；通用 `(N, H)` 架构见 [docs/intent/universal-nh-architecture.md](docs/intent/universal-nh-architecture.md)；动作空间 `MultiDiscrete([134, 4])`（[ADR-0001](docs/adr/0001-template-action-space.md) / [ADR-0004](docs/adr/0004-suit-head.md)）。
> - 评分：RandomBot=0 单基准（[ADR-0012](docs/adr/0012-single-gauge-and-greedy-removal.md)）+ 在线 OpenSkill（[ADR-0011](docs/adr/0011-openskill-rating-core.md)）+ 发布绝对表走独立 probit-MLE（[ADR-0013](docs/adr/0013-drift-free-rating-channel.md)）。
> - **当前桌面/网页内置 6 档全通用 `(N, H)` 天梯**（`packaging/bundle/manifest.json`，16,800 局联合 Probit-MLE 标定，纯 NumPy fp16 `.npz`，无需 PyTorch，无 `random` 导出）：`Lv.1 入门`（**μ=83.0**）→ `Lv.2 进阶`（**μ=160.7**）→ `Lv.3 高手`（**μ=218.0**）→ `Lv.4 精英`（**μ=251.6**）→ `Lv.5 大师`（**μ=265.3**）→ **`Lv.6 万象宗师`（150M 通用模型，μ=274.6）**。
> - **研究基线（84,400 局 `2×7` Master Ladder）**：C99 阶段相变搜索 `search_F1_actcond_h512_40m`（**μ=271.6**）> raw PPO `F1_actcond_h512_40m`（**μ=265.0**）> `F1_full_20m`（**μ=249.9**）>> 旧平顶 ResNet `bres221_9M`（**μ=198.2**），见 [paper-master-ladder.md](docs/experiments/paper-master-ladder.md)。
> 历史口径（旧 `tier`、revision-2）与当前数字**禁止混比**；完整边界见实验索引。

## 快速开始

需要 Python 3.12 + [uv](https://docs.astral.sh/uv/)。

```bash
uv sync                    # 基础依赖：规则核心 / 人机 / 评级 / 网页与桌面牌桌（无 torch）
uv sync --group train      # 训练额外依赖：torch / numpy / tensorboard

uv run 7g523-web           # 浏览器牌桌（默认加载 6 档通用 fp16 .npz，无需 torch）
uv run 7g523-desktop       # 原生桌面窗口（无 PyTorch 纯 NumPy 通用推理；打包指南：docs/packaging.md）
uv run 7g523               # 随机 bot 演示一局
uv run 7g523-play          # 终端人机对战（默认 RandomBot）
```

训练与评估示例（完整手册见 [docs/training.md](docs/training.md)）：

```bash
uv run --group train 7g523-train --exp-name stage1 --total-timesteps 300000
uv run --group train 7g523-eval --checkpoint runs/<run>/agent.pt --episodes 1000 --opponent random
```

### 入口命令

| 命令 | 作用 |
|---|---|
| `uv run 7g523-web` | 浏览器牌桌：2–4 人 × 5–9 张自由对战、随打随停单局排位（Just Rank）、本地账号与 12 枚成就徽章；内置纯 NumPy 6 档通用模型，无需 PyTorch（手册：[docs/human-play.md](docs/human-play.md)） |
| `uv run 7g523-desktop` | 原生桌面窗口（`pywebview` + 内置本地服务，支持 `--browser` / `--smoke-test`；打包指南：[docs/packaging.md](docs/packaging.md)） |
| `uv run 7g523` | 随机 bot 演示一局 |
| `uv run 7g523-play` | 终端人机对战；打 `.pt` checkpoint 需 `--group train`（手册：[docs/human-play.md](docs/human-play.md)） |
| `uv run --group train 7g523-train` | `2×7` PPO 训练（手册：[docs/training.md](docs/training.md)） |
| `uv run --group train 7g523-eval` | 批量评估 checkpoint |
| `uv run --group train 7g523-elo` | 命令行 10 局定级会话（研究向，独立 `seven523.placement`） |

### Python 调用

```python
from seven523.env import Seven523Env

env = Seven523Env(seed=0)          # opponents=None 时自动配 RandomBot
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(0)
```

规则核心也可单独使用：`Game` / `GameState` / `classify` / `beats` / `CATALOG` / `action_mask` 均从 `seven523` 顶层再导出（见 [src/seven523/__init__.py](src/seven523/__init__.py)）。

## 仓库结构

```
src/seven523/      规则核心 + 训练 / 评分 / 定级 / 人机 / 搜索的全部模块
tools/             薄 CLI 研究工具（只依赖 seven523，可独立删改）
tests/             859 项测试（规则 golden、接口回归、跨模块集成）
docs/              规则 / 设计 / ADR / 计划 / 实验报告（入口见下）
runs/ traces/ artifacts/   训练与实验运行产物（gitignored，文档中的路径为示例）
ppo-implementation-details/   外部 PPO 参考实现（git submodule）
```

### 模块地图

| 分组 | 模块 | 职责 |
|---|---|---|
| 规则核心 | `cards` / `rules` / `combos` / `actions` / `game` | 牌与序、规则、牌型判定与比较、固定动作目录、`Game` 状态机 |
| 对局驱动 | `policies` / `match` / `env` | 脚本策略、`Match` 唯一对局驱动、`Seven523Env`（Gymnasium） |
| 轨迹与录制 | `trace` / `play` / `record` | 轨迹格式、终端对局与回放、批量录制接缝 |
| 训练 | `ppo` / `networks` / `train` / `eval` / `metrics` / `league` / `bootstrap` / `power` / `twin` / `history` | PPO 数学与循环、网络、评估、指标、联赛/PFSP、bootstrap-arena、实验模块 |
| 通用 `(N, H)` 与推理 | `universal` / `universal_net` / `universal_ppo` / `train_universal` / `fastenv_nh` / `npnet` | 任意人数/手牌规则与网络、通用 PPO 训练、无 PyTorch 纯 NumPy `.npz` 推理运行时 |
| 评分与阶梯 | `elo` / `ladder` / `duel` / `arena` / `study` / `mle` | 在线评分、定级编排、双人换座比较、联盟赛、manifest 发布、独立 probit-MLE |
| 对手与先验 | `prior` / `pool` / `placement/`（含 `fast_rank`） | 轨迹 S1 先验、对手池、极速自适应排位（`FastRankSession`）与 CLI 定级（`7g523-elo`） |
| 网页与桌面牌桌 | `web/`（含 `profile`） / `desktop` | 本地 HTTP 服务、单页牌桌、本地账号/成就/Trace 统计、原生桌面启动器 |
| 研究工具 | `tools/*.py` | `export_npz.py`（`.pt → .npz` 量化导出）、`play_ladder.py`、`build_ladder.py`、`head_to_head.py`、`refit_mle.py`、`fit_trace_prior.py`、`arena.py` 等 |

各模块的角色、依赖与接口定义见 [DESIGN.md](DESIGN.md) §1–§2 与 §8。

> **资产现状**：网页与桌面端默认使用 `packaging/bundle/` 中的 6 档纯 NumPy 通用 fp16 `.npz` 模型（`manifest.json` + `prior.json` + `models/univ_*.npz`），总计约 `24 MiB`，无需 PyTorch 或 C 编译器即可运行。旧 `2×7` 非通用模型与 `deal-twin` / 经典网页定级已从网页与桌面端退役（仅保留用于研究脚本与独立 `7g523-elo` CLI）。

## 文档导航（单一事实源）

| 主题 | 入口 |
|---|---|
| 规则（唯一事实源） | [RULES.md](RULES.md) |
| 领域语言 / 术语表 | [CONTEXT.md](CONTEXT.md) |
| 设计文档 / 模块接缝 | [DESIGN.md](DESIGN.md) |
| 架构决策记录 | [docs/adr/](docs/adr/)（ADR-0001 – ADR-0014） |
| 全部计划、待办、已否决 | [docs/plans.md](docs/plans.md) |
| 实验报告索引 + 当前结论 + 规范数字 | [docs/experiments/README.md](docs/experiments/README.md) |
| 训练 / 评估手册 | [docs/training.md](docs/training.md) |
| 人机对战 / 定级 / 浏览器手册 | [docs/human-play.md](docs/human-play.md) |
| 桌面客户端 / Windows `.exe` 打包 | [docs/packaging.md](docs/packaging.md) |
| 下一步方向备忘（value / belief / policy） | [save.md](save.md) |
| 后 v5 结构性选项决策备忘 | [docs/post-v5-structural-options.md](docs/post-v5-structural-options.md) |
| 外部 PPO 参考实现 | [ppo-implementation-details/](ppo-implementation-details/)（submodule） |

**阅读约定**：每个主题只有一个事实源；结论回填到 `docs/experiments/README.md`，新决策写成 ADR，任务状态只维护在 `docs/plans.md`。历史报告（牌型族变更、revision-2 及其之前）只作历史记录，旧数字不得与当前口径混比；每份报告顶部的状态横幅标明其口径。

## 开发

```bash
uv run pytest -q -n 4      # 859 passed（2026-09-29）
```

- 文档均为中文；代码/数据论断给 `file:line` 或命令。
- 单一 owner 接缝：`record` 批量录制、`policies` spec 语法、`study` manifest writer、`prior` 核心、`metrics`/`league`、`placement/`（[ADR-0010](docs/adr/0010-single-owner-seams.md)）。
- 新增实验按 [docs/plans.md](docs/plans.md) 的 T 编号登记；完成后回填实验索引与规范数字表。

## Research & Reproducibility

Paper-specific experiment scripts, reviewer controls, cloud launch scripts, and LaTeX asset generators are cleanly separated from production code under [`research/`](research/) and [`tests/research/`](tests/research/). See [`research/README.md`](research/README.md) for the code boundary and [`research/REPRODUCE.md`](research/REPRODUCE.md) for step-by-step reproduction commands and the artifact-to-PDF provenance map.
