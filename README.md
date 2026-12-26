# LottoLab v4.0 · 省心选号器 & 多流派实盘竞技场

面向 **中国福利彩票双色球（SSQ）** 与 **中国体育彩票超级大乐透（DLT）** 的极简选号、预算自适应组合优化、真实实盘对账与多流派算法实验平台。

> 完整 19 派方法技术总表、16 派最优权重占比与 Round 0 → Round 4 盲测进步报告见：[docs/optimization-report-v3.md](docs/optimization-report-v3.md)

## v4.0 / v3.2 核心升级

- **极简重构网页版**：从臃肿 5 Tab 重排为 **「今日选号 / 真实战绩 / 实用工具」** 三大直觉入口，首页打开直接看到当期推荐号、唯一主按钮「复制本期号码」与上期对账，所有次要细节收进折叠抽屉。
- **预算自适应出号（`v3.2`）**：支持 `¥10（5 注正交分散）`、`¥20（10 注广域正交）`、`¥40（旋转矩阵锁利 + 正交补充）` 一键切换。
- **几何防撞号升级（`v3.2`）**：在生日号、等差数列、连号、幸运尾数之外，新增投注单**横排/竖列/斜线图案**与心理号检测。
- **双排行榜 + 精锐瘦身（`v4.0`）**：严格区分**「实盘锁定榜（未来真考）」**与**「历史回测榜（过去考卷）」**，回测榜支持一键切换**「精锐 8 派」** vs **「全量 19 派」**。
- **真实大模型选手入场（`v4.0`）**：支持在 `.env` 配置 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`（兼容 OpenAI 格式），每期独立交卷并同期锁盘参与真盘 PK（未配置时安全跳过）。

## 核心特性

1. **官方真实数据直连 & 本地 SQLite 缓存**
   - 直接同步福彩网官方双色球 API 与体彩网官方大乐透 API（支持 500–1000 期拉取与增量自动对账）。
2. **7 大阵营 × 19 位全谱系流派选手同台 PK**
   - **大数据回归**：大数据 GBDT 回归（13 维纯时序特征 + 强正则浅层直方图树）、BVAR(3) Minnesota 衰减先验 × 泊松、序列滑窗神经网络（早停 Adam MLP + 反射修正球位核）
   - **开源高阶**（参考 `KittenCN/KL8-Lottery-Analyzer`、`lottery_easy` 重构）：高斯 Copula × Dirichlet 谱特征、关联规则 × 四象限互信息（经验贝叶斯平滑 Lift）、连续时间量子游走 · 酉干涉派
   - **AI 与演化**：机器学习滑窗派（Z-score 闭式岭回归）、共现图 PageRank（PMI 拓扑图）、多目标遗传算法（Jaccard 精英去重防坍缩）
   - **传统统计**：冷热温均衡派、遗漏均值回归派、修正贝叶斯 Beta-Binomial、一/二阶马尔可夫转移链
   - **梅花易数 & 赛博玄学**：正宗梅花易数 · 体用生克（本卦/互卦/变卦 + 通关五行）、干支五行 × 洛书九宫
   - **对照组**：纯随机机选（照妖镜）、蒙特卡洛抽样
   - **集成裁判**：Hedge 在线学习裁判（85% 去冗余黄金先验 + 15% 在线指数权重微调）、v3.0 终极融合进化体（Walk-Forward 多代进化 + 防过拟合守门员）
3. **严格「屏蔽当期→自己推算→再检验」零泄露盲测体系**
   - 三段物理隔离：前 600 期冷启动 → 中间 250 期 Dev 调优 → 最近 150 期独立盲考卷 Test（5 组独立随机种子均值）；
   - 按官方真实奖级表逐注结算 ROI、中奖期率、12 码大底均中、`Log-Loss / Brier` 概率校准分与超几何 `z / p` 显著性检验。
4. **组合数学 & 博弈论工具箱**
   - **次模正交覆盖 + 最优后区分散**：双色球 Top-5 互异蓝球；大乐透 Disjoint Top-10 互异对（5 注覆盖 83.3% 后区）；
   - **旋转矩阵缩水（Covering Design）**：中 6 保 4 / 保 3、中 5 保 4 / 保 3 紧凑注单与覆盖率校验；
   - **条件缩水 + 反热门防撞号评分** & **期前锁定自动对账本**。

## v3.0 盲测进步速览（独立 150 期盲考卷 · 5 组种子均值）

| 彩种 | 指标 | 纯随机 (5 注) | Round 0 优化前 | Round 4 (v3.0) | 净提升 (vs R0) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **双色球** | 5 注中奖期率 | 19.07% | 26.67% | **36.80% ± 0.26%** | **+10.13 pp** |
| **双色球** | 校准 Log-Loss | 0.43073 | 0.40377 | **0.40193** | **-0.00184** |
| **双色球** | 单期唯一覆盖球 | 16.4 + 4.0 | 18.6 + 4.1 | **27.4 + 5.0** | **+8.8 红 +0.9 蓝** |
| **大乐透** | 5 注中奖期率 | 26.53% | 30.00% | **34.00% ± 3.60%** | **+4.00 pp** |
| **大乐透** | 校准 Log-Loss | 0.44536 | 0.42461 | **0.42230** | **-0.00231** |
| **大乐透** | 单期唯一覆盖球 | 15.2 + 5.9 | 16.6 + 6.9 | **24.4 + 10.0** | **+7.8 前 +3.1 后** |

## 快速启动

```bash
git clone https://github.com/jevangao/LottoLab.git
cd LottoLab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

首次启动会自动拉取双色球与大乐透各 500 期官方历史开奖数据（可在页面右上角同步），浏览器访问：<http://127.0.0.1:8787>

## Windows 挂机自动出号 & 飞书推送（推荐）

由于实测 GitHub Actions 海外机房会被福彩（`403`）/ 体彩（`567`）官方接口拦截，推荐用常开的 Windows 电脑一键挂载定时任务：

```powershell
git clone https://github.com/jevangao/LottoLab.git
cd LottoLab
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

脚本会自动创建 `.venv`、安装依赖、引导填写 `.env`（飞书自定义机器人 `FEISHU_WEBHOOK_URL` 与可选 `FEISHU_SECRET`），并注册两条 Windows 计划任务（错过时间开机自动补跑）：

- `LottoLab_Pick`：每天 **18:00** 自动检查升级代码 + 判断开奖日（二/四/日双色球，一/三/六大乐透，周五跳过）→ 出 5 注并锁定存证 → 推送飞书卡片
- `LottoLab_Settle`：每天 **22:30** 自动检查升级代码 + 开奖后结算对账 → 推送战绩与累计账本卡片

每次定时运行前会自动执行 `git pull --ff-only origin main`（若 `requirements.txt` 有变更还会自动更新依赖）；若临时断网则自动沿用当前版本照常出号。

若某天官方接口连接失败，机器人也会自动向飞书发送橙色告警提醒。手动测试预览：

```powershell
.venv\Scripts\python.exe -m backend.daily_job --mode pick --lottery dlt --dry-run
```

> 卸载定时任务：`Unregister-ScheduledTask -TaskName LottoLab_Pick, LottoLab_Settle -Confirm:$false`

## 持续迭代优化工作流

以后每次想新增流派、调参或做新一轮优化，建议按统一闭环推进：

1. **运行离线冒烟测试**（CI 也会在每次 push 时自动执行）：
   ```bash
   python -m tests.smoke_test
   ```
2. **执行严格无未来函数盲测基线**（数据先通过页面或 `sync_lottery(..., 1000)` 同步到本地 SQLite）：
   ```bash
   python -m backend.benchmark_lab
   ```
3. **运行 Round 0 → Round 4 全链路多轮验证**，结果输出到 `reports/goal_lab/`，并与 `reports/v3_baseline/` 快照对比：
   ```bash
   python -m backend.run_goal_verification
   ```
4. 只有 **Test 独立盲考卷** 上指标真实变好（且未引入未来函数/过拟合），才合入 `main` 分支并更新报告版本。

## 项目结构

```text
LottoLab/
├── backend/
│   ├── app.py                   # FastAPI 接口服务
│   ├── config.py                # 彩种配置与官方奖级表
│   ├── database.py              # SQLite 历史开奖/期前锁定/进化代际存储
│   ├── fetcher.py               # 福彩/体彩官方 API 同步
│   ├── stats_engine.py          # 卡方随机性检验与冷热遗漏分析
│   ├── postprocess.py           # 旋转矩阵、条件缩水、防撞号评分、守号回测
│   ├── backtester.py            # Walk-Forward 滚动回测与竞技场推理
│   ├── evolution.py             # 多代 Walk-Forward 遗传进化与过拟合守门员
│   ├── benchmark_lab.py         # 三段隔离零泄露盲测基线脚本
│   ├── run_goal_verification.py # 多轮迭代 5-Seed 独立盲考验收脚本
│   └── strategies/              # 19 位全谱系预测流派实现
├── frontend/
│   └── index.html               # 交互式 Web 看板 (Chart.js)
├── docs/
│   └── optimization-report-v3.md # 完整方法总表与 v3.0 迭代战报
├── reports/v3_baseline/         # v3.0 轻量 JSON 基线快照
├── tests/smoke_test.py          # 无网络离线冒烟测试
├── .github/workflows/ci.yml     # GitHub Actions 自动回归检查
├── requirements.txt
└── run.py
```

## 科学声明

中国福利彩票双色球与体育彩票大乐透均为独立的物理随机摇奖事件，本项目用于数据科学建模、概率校准、组合数学覆盖设计与娱乐回测，无法打破长期负数学期望。请理性看待、切勿沉迷投入。
