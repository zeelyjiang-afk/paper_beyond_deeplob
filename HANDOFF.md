# 实验交接文档（HANDOFF）

本文件用于将云端已完成的代码修复、A 股 40 维纯十档盘口数据构建与验证工作，无缝交接给本地客户端（配合 `google-colab-cli` 租用 Colab GPU）执行后续完整训练与结果分析。

---

## 1. 项目现状与已完成工作

### 1.1 论文源码一致性审查与 Bug 修复（原 5 个 FI-2010 脚本）

已对照 `paper.pdf`（*"Beyond DeepLOB: Novel Deep Learning Architectures for Mid-Price Prediction of Limit Order Book"*）完成源码核对，并修复以下问题（保留论文 Table 2 中的各模型默认训练配方与核心网络结构不变）：

- **`pvslob_cross_attention.py`（严重 Bug）**：修复 **EMA 最佳权重错位**——原实现验证时用 EMA 影子权重，保存 `best_state` 时却拷贝了原始未平滑权重，测试前又调用 `evaluate(..., ema=ema)` 用**早停最后一轮的 EMA 权重**覆盖了 `best_state`。现改为在 `with ema.average_parameters():` 内保存最佳 EMA 权重至 `best_state` 与 `_best.pt`，测试时改为 `ema=None` 评估该最佳 checkpoint。
- **`pvslob_cross_attention.py`（路径 Bug）**：修复 `--norm DecPre` 硬编码 `1.NoAuction_DecPre/` 的路径错误，正确映射至 `1.NoAuction_Zscore` / `3.NoAuction_DecPre`。
- **`pvslob.py`、`pvslob_cross_attention.py`（隔离期默认值）**：新增 `--embargo`（默认 `100`，消除 `k=100` 时训练集末尾标签向前触及验证集首帧的 1 步重叠；传入 `--embargo 99` 可复现旧论文切分）。
- **`sal.py`**：`SparseAttention` 改为 `scatter_` 精确 top-k 索引掩码（避免分数并列时保留超过 `top_k` 个位置），并增加 `assert args.top_k >= 1`。
- **`pvslob.py`、`pvslob_cross_attention.py`**：`BiN.forward()` 中的 `std2[std2 < 1e-4] = 1` 改为 `torch.where`，消除原地修改引发的 autograd 风险。
- **全部 5 个脚本通用修复**：
  - `evaluate()` 改为按样本数加权的平均 loss；
  - `deeplob.py` / `vglob.py` / `sal.py` 在 `sched.step()` 之前记录真实本轮学习率；
  - 自动创建 `--out` 父目录，并仅从末尾安全裁剪 `.json` 后缀；
  - `pvslob.py` 补存 `_best.pt`；补全 `pvslob.py` / `pvslob_cross_attention.py` 的 JSON 字段（`n_params`、`num_heads`、`k_raw`、`n_feats`、`embargo`、`protocol`）；补回 `pvslob_cross_attention.py` 的 `plt.figure(figsize=(6,4))` 与混淆矩阵图 `_confusion.png`；
  - 纠正 `pvslob_cross_attention.py` 头部注释中写反的奇偶层注意力轴说明与 `--no-crossattn` 帮助文字；同步更新 `README.md`。

> 上述修复已通过语法检查、合成 FI-2010 数据集 5 脚本冒烟测试及专项单元测试（EMA 对齐、并列 top-k、BiN 零方差反向传播、样本加权损失）。

### 1.2 A 股 40 维纯十档盘口新管线（新增文件）

原 5 个 FI-2010 脚本保持完整兼容，A 股实验通过以下新增脚本运行：

| 文件 | 用途 |
|---|---|
| `ashare_prepare_data.py` | 通过 Hugging Face 签名直链 + DuckDB 行组裁剪按日拉取 `venvoo/china-a-share-l2-level2-limit-order-book-tick-data` 的 `行情.parquet`；完成十档交替重排、价格 `÷10,000`、防哨兵值清洗、早/午盘独立切段、按股训练集 Z-Score 及分位数均衡三类标签标定。 |
| `ashare_train.py` | 统一段感知 `AShareLOBDataset`（严格保证滑窗与未来标签均不跨段/午休/日/股），内置全部 5 个 40 维模型与已修复的训练/评估逻辑（含分股测试指标 `test.per_stock`），支持论文默认配方与 `--matched-recipe` 统一配方。 |
| `run_ashare_experiments.sh` | 调度 45 组实验矩阵（`5 模型 × k∈{10,50,100} × seed∈{42,1,2}`），自动跳过已完成的 JSON 支持断点续跑，支持 `EXTRA_ARGS` 透传。 |

### 1.3 云端已完成验证与交接原因

- 云端已完成 20 个交易日 × 5 只大盘股数据集构建、全套无泄露与边界完整性检验，以及全部 5 个模型在真实 A 股数据上的 2 轮 CPU 端到端冒烟测试与单元测试（EMA 最佳权重对齐、`SAL40` 并列 `top_k=20`）。
- 由于云端开发机为纯 CPU（4 vCPU、无 GPU），且不支持在云端完成 `google-colab-cli` 的 Google OAuth 交互登录，故将代码、已构建数据集与本文档推送至 GitHub，交由本地客户端通过 `google-colab-cli` 租用 Colab GPU 完成正式训练与分析。

---

## 2. 仓库内已提交的数据集说明（开箱即用，无需重下）

- **数据文件**：
  - `data/ashare_5stocks_20d_40f.npz`（26.46 MB）
  - `data/ashare_5stocks_20d_40f_meta.json`（完整元信息、阈值与各划分三类占比）
  - 注：`data/manifests.parquet` 已在 `.gitignore` 中忽略，无需提交。
- **股票池（5 只沪深 300 高流动性大盘股）**：`300750.SZ`（宁德时代）、`600036.SH`（招商银行）、`600519.SH`（贵州茅台）、`300059.SZ`（东方财富）、`601318.SH`（中国平安）。
- **时间范围（20 个连续干净交易日，2026-11-30 至 2026-12-25）**：
  - **Train（12 天）**：`20261130`–`20261215`（284,388 行）
  - **Val（3 天）**：`20261216`–`20261218`（71,058 行）
  - **Test（5 天）**：`20261221`–`20261225`（118,419 行）
  - **合计**：**473,865 行**、**200 个半日连续竞价段**（`09:30:00–11:30:00` 与 `13:00:00–14:56:59`，全量 `inv=0, dedup=0, short=0, missing=[]`）。
- **特征与预处理口径**：
  - `X`：40 维纯十档盘口，按 FI-2010 交替列顺序 `[ask_px1, ask_vol1, bid_px1, bid_vol1, ..., ask_px10, ask_vol10, bid_px10, bid_vol10]` 排列；价格已 `÷10,000` 并通过 `[0.5, 1.5] × prev_close` 防哨兵校验；**仅在 Train（前 12 天）按股票计算 Z-Score 均值/方差**，原样应用于 Val / Test。
  - `G_raw`（供 `VGLOB40`）：未经 Z-Score 的 `[rel_spread = (ask_px1 - bid_px1) / mid, obi = (bid_vol1 - ask_vol1) / (bid_vol1 + ask_vol1 + 1e-8)]`，避免跨股价量纲失真；训练时在 `ashare_train.py` 内按训练窗口均值/方差做一次标准化。
  - `Y`：FI-2010 平滑收益率标签 `0=Up`, `1=Stationary`, `2=Down`, `-1=invalid`，按**训练集每只股票对称 1/3 分位数**标定 `alpha`（并设下限 `1e-12` 保证精确零收益恒归入 `Stationary`）。

### 2.1 分位数阈值（`alpha`，bps）与各划分三类占比

| `--k-index` | Horizon（约秒数） | `300750.SZ` | `600036.SH` | `600519.SH` | `300059.SZ` | `601318.SH` | Train (Up/Stat/Down) | Val (Up/Stat/Down) | Test (Up/Stat/Down) |
|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `0` | `k=5` (~15s) | 1.361 | 0.930 | 0.781 | **0.000\*** | 0.726 | 31.89 / 34.86 / 33.25% (`n=271,908`) | 26.38 / 46.05 / 27.56% (`n=67,938`) | 28.85 / 40.86 / 30.28% (`n=113,219`) |
| `1` | `k=10` (~30s) | 2.179 | 1.186 | 1.354 | 0.812 | 1.093 | 32.38 / 33.33 / 34.28% (`n=271,308`) | 26.81 / 44.98 / 28.21% (`n=67,788`) | 29.60 / 39.38 / 31.02% (`n=112,969`) |
| `2` | `k=20` (~60s) | 3.226 | 1.680 | 2.105 | 1.622 | 1.637 | 32.11 / 33.33 / 34.56% (`n=270,108`) | 26.23 / 45.35 / 28.42% (`n=67,488`) | 29.79 / 39.67 / 30.54% (`n=112,469`) |
| `3` | `k=50` (~150s) | 5.023 | 2.644 | 3.191 | 2.686 | 2.528 | 32.13 / 33.33 / 34.54% (`n=266,508`) | 27.10 / 43.88 / 29.02% (`n=66,588`) | 29.93 / 40.67 / 29.40% (`n=110,969`) |
| `4` | `k=100` (~300s) | 7.097 | 3.527 | 4.620 | 3.738 | 3.697 | 32.57 / 33.33 / 34.10% (`n=260,508`) | 28.66 / 42.74 / 28.60% (`n=65,088`) | 30.30 / 41.04 / 28.66% (`n=108,469`) |

> `*` `k=5`（~15s）下 `300059.SZ` 超过 1/3 的平滑收益率为精确 `0.0`，下限保护 `1e-12` 已将其归入 `Stationary`。主实验矩阵使用 **`k ∈ {10, 50, 100}`（即 `--k-index 1, 3, 4`）**，各股阈值均为正且训练集精确均衡（`Stat=33.33%`）。

### 2.2 5 个 40 维模型参数量与默认训练配方（`ashare_train.py`）

| `--model` | 类名 | 参数量 | 默认 LR | Batch | Scheduler | Patience | 特殊项 |
|---|---|---:|---:|---:|---|---:|---|
| `deeplob` | `DeepLOB40` | 143,907 | `1e-2` | 64 | `cosine` | 10 | `conv3=(1,10)` |
| `vglob` | `VGLOB40` | 145,059 | `1e-2` | 64 | `cosine` | 100 | `drop_last=True`，相对价差 + OBI FiLM |
| `sal` | `SAL40` | 441,123 | `3e-3` | 64 | `cosine` | 10 | 2 层 4 头精确 `top_k=20`，`Dropout(0.1)` |
| `pvslob` | `PVSLOB40` | 2,039,000 | `1e-4` | 256 | `none` | 100 | 双流 BiN（价/量），`hidden_dim=40` |
| `pvslob_ca` | `PVSLOBCA40` | 2,043,280 | `1e-4` | 256 | `none` | 20 | 双向交叉注意力 + **修复版 EMA (`decay=0.999`)** |

---

## 3. 本地客户端接管实验操作指南（`google-colab-cli`）

### 3.1 环境准备

```bash
# 1. 拉取最新代码与数据集
git pull origin main

# 2. 安装官方 google-colab-cli（Linux / macOS）
uv tool install google-colab-cli
# 若使用本地桌面端 Antigravity，也可选装插件：
# agy plugin install https://github.com/googlecolab/google-colab-cli

# 3. 首次授权与状态/余额检查
colab whoami
colab usage
```

### 3.2 分阶段执行策略（控制 Compute Units 成本）

1. **阶段 1 — 快速验证（10 组）**：`seed=42`，`k=10`（`--k-index 1`）与 `k=100`（`--k-index 4`）下各跑 5 个模型，确认 GPU 吞吐、收敛曲线及初步排名。
2. **阶段 2 — 完整对照矩阵（45 组）**：`5 模型 × k∈{10, 50, 100} × seed∈{42, 1, 2}`。直接调用 `run_ashare_experiments.sh`，会自动跳过阶段 1 已完成的 10 组 JSON。
3. **阶段 3 — 统一配方消融（可选，45 组）**：传入 `EXTRA_ARGS="--matched-recipe"`（统一 `lr=5e-4, batch_size=64, cosine, patience=20`），输出至 `results_ashare_matched/`，用于回应论文 Sec. 3.4 中关于不同优化器配方干扰的讨论。

### 3.3 `google-colab-cli` 完整调度命令示例

> 注意：
> - **始终显式传 `-s ashare-gpu`**，避免随机 session 名导致后续命令歧义；
> - 优先申请 `--gpu L4` 或 `--gpu A100`；若返回 `400`（当前账户无配额/权限），降级为 `--gpu T4`；
> - 长时间训练请加 `PYTHONUNBUFFERED=1` 持续输出日志，避免静默超时；
> - 若本地 `colab ssh` 不可用（无 ssh key 等），可改用 `colab exec` 配合 `%%bash` 或 `subprocess.run(..., check=True)`。

```bash
# 1. 创建 GPU 会话（配额不足时把 A100 换成 L4 或 T4）
colab new -s ashare-gpu --gpu A100
colab status -s ashare-gpu

# 2. 安装额外依赖（Colab 镜像通常已带 torch/numpy/sklearn/matplotlib）
colab install -s ashare-gpu torch-ema

# 3. 上传训练脚本与 26.5 MB 数据集
colab ssh -s ashare-gpu -- 'mkdir -p /content/data /content/results_ashare /content/results_ashare_matched'
colab upload -s ashare-gpu ashare_train.py /content/ashare_train.py
colab upload -s ashare-gpu run_ashare_experiments.sh /content/run_ashare_experiments.sh
colab upload -s ashare-gpu data/ashare_5stocks_20d_40f.npz /content/data/ashare_5stocks_20d_40f.npz

# 4. 阶段 1：快速验证（seed=42, k=10 & k=100, 共 10 组）
colab ssh -s ashare-gpu -- 'cd /content && chmod +x run_ashare_experiments.sh && PYTHONUNBUFFERED=1 bash -c '\''
set -euo pipefail
for spec in "1 10" "4 100"; do
  read -r ki k <<< "$spec"
  for m in deeplob vglob sal pvslob pvslob_ca; do
    out="results_ashare/${m}_k${k}_seed42.json"
    if [[ -s "$out" ]]; then echo "SKIP $out"; continue; fi
    python3 ashare_train.py --data data/ashare_5stocks_20d_40f.npz --model "$m" --k-index "$ki" --seed 42 --out "$out"
  done
done
'\'''

# 5. 拉回阶段 1 结果检查
mkdir -p results_ashare
colab download -s ashare-gpu /content/results_ashare ./results_ashare

# 6. 阶段 2：完整 45 组对照矩阵（自动跳过阶段 1 已完成的 10 组）
colab ssh -s ashare-gpu -- 'cd /content && PYTHONUNBUFFERED=1 DATA=/content/data/ashare_5stocks_20d_40f.npz PYTHON=python3 RESULTS=/content/results_ashare bash run_ashare_experiments.sh'
colab download -s ashare-gpu /content/results_ashare ./results_ashare

# 7. 阶段 3（可选）：统一配方消融（--matched-recipe）
# colab ssh -s ashare-gpu -- 'cd /content && PYTHONUNBUFFERED=1 DATA=/content/data/ashare_5stocks_20d_40f.npz PYTHON=python3 RESULTS=/content/results_ashare_matched EXTRA_ARGS="--matched-recipe" bash run_ashare_experiments.sh'
# mkdir -p results_ashare_matched
# colab download -s ashare-gpu /content/results_ashare_matched ./results_ashare_matched

# 8. 【安全铁律】完成或中断后立即释放 GPU 实例并核实！
colab stop -s ashare-gpu
colab sessions
```

> **成本安全提醒**：Colab GPU 从 `colab new` 到 `colab stop` 全程按 Compute Units 计费，即使处于 idle 也会持续扣费。任何异常中断或完成下载后，务必立即执行 `colab stop -s ashare-gpu` 并用 `colab sessions` 确认没有残留运行中的实例。

---

## 4. 实验完成后的结果汇总与重点分析清单

每个运行在 `results_ashare/` 下产出：
- `{model}_k{k}_seed{seed}.json`：含 `model`, `k_raw`, `n_params`, `use_ema`, `best_epoch`, `best_val_f1`, `test`（含 `accuracy`, `macro_f1`, `loss`, `report`, `confusion_matrix`, `per_stock`）, `history`, `hyperparams`（VGLOB 额外含 `gate_train_mean`, `gate_train_std`）。
- `{model}_k{k}_seed{seed}_best.pt` 与 3 张诊断图（`_loss_curve.png`, `_f1_bar.png`, `_confusion.png`）。

建议本地客户端在阶段 2（及阶段 3）完成后，重点输出以下 4 项分析：

1. **论文 Table 3 同款总表**：各模型在 `k = 10, 50, 100` 下 3 个 seed 的 **Test Accuracy & Macro-F1（均值 ± 标准差）** 以及相对 `DeepLOB40` 的 `ΔF1 (pp)`——核验 A 股 3s L2 上是否依然呈现“短 horizon `VGLOB` 领先、长 horizon `PVSLOB` 领先”。
2. **`PVSLOB40` vs `PVSLOBCA40`（关键验证）**：在修复 EMA 最佳权重错位 bug 后，比较两者在 3 个 horizon 上的差距——验证论文中 Cross-Attention 全面落后（`-0.79 / -1.23 / -0.84 pp`）的负面结论在修复后是否改善或逆转。
3. **分股指标与方向反转错误**：汇总 `test.per_stock`（检查高价股茅台 `600519.SH` 与低价股东方财富 `300059.SZ` 之间的差异）以及 `test.confusion_matrix` 中的反向错误数（`Up→Down` + `Down→Up`，对应论文 Sec. 3.3.2）。
4. **默认配方 vs `--matched-recipe` 对比**（若执行阶段 3）：观察在统一优化器/学习率/batch/早停条件下，各架构排名和相对增益是否发生变化。

---

## 5. 后续扩展数据（可选）

如需扩展股票池、拉取更多交易日或改用 `pooled` 阈值模式，在配置好 `HF_TOKEN`（Read 权限，且已在 Hugging Face 完成原仓库 Like + Follow + Request access）的环境中直接运行：

```bash
export HF_TOKEN=...
python ashare_prepare_data.py \
  --symbols 300750.SZ,600036.SH,600519.SH,300059.SZ,601318.SH \
  --n-days 20 \
  --end-date 20261225 \
  --train-days 12 \
  --val-days 3 \
  --threshold-mode per_stock \
  --out data/ashare_5stocks_20d_40f.npz
```
