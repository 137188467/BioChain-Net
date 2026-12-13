# BioChain-Net · 类脑动态脉冲联想与结构化提取网络

> 一种区别于纯反向传播大模型的**类脑局部学习 + 脉冲推理**架构：模拟神经元激活、突触可塑性、语义预激活与突触修剪，支持持续生长与知识提炼。
> **中文快递收件人信息结构化提取**只是验证场景，核心是类脑网络本身。

**核心立意（不可妥协）：端到端纯神经。** 原始字符（raw，含繁体/全角/emoji/生僻字）**直接进网络**，结构化字段**由网络直接输出 raw span**。表示与决策路径中**不得有正则、硬编码关键词、词典匹配或规则特征前端**；词表/区划仅作**可消融先验**。正字法映射只允许存在于两处工具层：训练金标对齐、评测等价度量——不作用于网络输入/输出。宁可短期精度低，也要守住纯神经立意。

---

## 当前状态（V2.0 · 2026-12-14）

**当前主权重 `sft_v2_base.pt` = 整合全量重训候选 `be06185a`**（98,236 条整合集 × 4 轮，从 `pretrain_v2_base_v2.pt` 起步，端到端纯神经 Seq2JSON，字节级 264 词表零 OOV）。六道门禁全部历史新高：

| 全枚举地理探针 | 永久硬case | 900 独立留出 | 1,200 冻结盲测 | 500 开放商业基准 | 自动化合规 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **99.64%** | **12/13** | **100%** | **99.58%** | **99.2%**（JSON 100%） | pytest 13/13 |

- 盲测缺省份桶 98.21%（omniformat 稀释事故 91.07% 已收复）；港澳台别名（`香港九龙旺角`、`澳门氹仔 +853`）两条已知回退已修复。
- 唯一剩余硬case `tw_postcode_floor` 涉及邮编金标口径冲突，待口径拍板后判定。
- **权重切换六项门禁**（pytest → 全枚举地理探针 → 永久硬case → 留出 → 盲测 → 商业基准）与**能力防遗忘三层机制**见 [`CONSTRAINTS.md`](CONSTRAINTS.md) 第五节。
- 双线训练：本地（AMD gfx1151 ROCm）与 Google Colab 同数据集同配方，见 [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb)（支持零上传从零预训练）。

### 历史：V1 脉冲序列标注阶段（2026-12-10 存档）

决策层为**逐槽位独立多标签 BiLSTM + CRF** 序列标注头（`bio_per_slot`），输入仅「可学习字符嵌入 + 脉冲电位」，无规则特征。7 个槽位：姓名 / 电话 / 省 / 市 / 区县 / **街道（乡级行政单位，可选）** / 详细地址。

**最佳模型 `biochain_street_w6.pt`**（351 训 × 6 轮，逐槽位损失加权，彻底 raw / 纯神经 / 零先验），在 149 条同分布留出 `test_street` 上实测：

| 字段级 | 整句 | 姓名 | 电话 | 省 | 市 | 区县 | 街道 | 详细地址 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **85.7%** | **51.7%** | 81.2 | 95.3 | 85.2 | 79.2 | 86.6 | 92.6 | 79.9 |

**演进与关键修复（均实测）：**

| 阶段 | 字段 | 整句 | 说明 |
| :--- | :--- | :--- | :--- |
| 线性头基线 | 54.0% | 0% | 24 维线性读出，地址 0% |
| MLP + 规则特征 | 58–60% | 7–10% | 含规则前端（已移除） |
| 彻底 raw + MLP | 76.9% | 25% | 去规则前端，可学习嵌入 |
| 逐槽位多标签（修复直辖市） | 80.6% | 34.3% | 省=市共享 span，省 52→84% |
| **逐槽位加权 + 6 轮** | **85.7%** | **51.7%** | 攻克地址 O 偏置空检，地址 52→80% |

- **直辖市修复**：省=市（如「北京市」）共享一个 span，统一单标签会互相覆盖；逐槽位独立多标签让同一位置同时归省与市，standard 类省 0/16 → 16/16。
- **金标对齐修复**：正字法规范流 + 精确 `rfind`（非贪心子序列），修复电话数字被误配到地址门牌（电话 14.8 → 97.3%）。
- **逐槽位损失加权**（地址 ×3、街道 ×1.5）攻克地址槽位 O 偏置/整段空检（空检 48 → 19）。
- 早期规则版曾在 12,000 条达字段 97.6% / 整句 91.1%，**违反纯神经立意已整体移除**，其成绩不代表网络能力。
- **扩量 plateau 已证实**：稳定训练下加数据无显著收益，瓶颈在边界建模与覆盖，非数据量。

完整设计、算法推导与实测详见 **[研发设计文档 `biochain_net.md`](biochain_net.md)**。

---

## 核心特性

- **端到端纯神经**：raw 字符 → 可学习字符嵌入 → 类脑脉冲动力学 → 逐槽位 BiLSTM+CRF → raw 字段 span。无规则特征前端、无输入归一化。
- **三层层级抽象 + 双权重存储**：特征层 / 字符·微柱层 / 概念·语法链层；长期慢权重（赫布）+ 短时快权重（STP）。
- **两阶段脉冲推理**：预激活优先子图 → 指令门控 + k-WTA 侧抑制扩散 → 不应期防死循环；低置信触发慢思考双轨回退。
- **逐槽位独立多标签解码**：7 槽位各自 O/B/I + 独立 CRF，一个位置可属多槽位（直辖市省=市）；逐槽位损失加权抗 O 偏置。
- **睡眠期知识提炼**：多路径跨步捷径发现 + 三级安全修剪（噪音删除 / 积木降级 / 否定门控加锁），修剪前反例回归校验。
- **领域无关内核 + 插件化任务**：`src/tasks/` 继承 `BaseTaskAdapter` 挂载新领域，共享词表与门控记忆。
- **统一硬件抽象**：`DeviceManager` 自动探测 NPU → ROCm → CUDA → DirectML → CPU；训练/评测默认 CPU（GPU 同步开销主导，并不更快）。
- **全国行政区划覆盖**：34 省级（含港澳台）/ 350 市 / 3027 区县。
- **本地可视化仪表盘**：Node.js / Express（`server.ts`），固定端口 3000；V2.0 研发验证工作台（M1–M5 里程碑、合规门禁、架构显存预算、7 字段契约沙盒）、指标卡、字段/噪声分桶、样本探查、纯神经实时识别。

---

## 架构概览

```
raw 字符
 → 可学习字符嵌入（繁/全角/emoji/生僻字同表，数据自学）
 → 类脑脉冲动力学（慢赫布 Top-K + 快 STP + 门控扩散 + k-WTA + 不应期）
 → 每位置网络状态（嵌入 + 各槽位脉冲电位 + 邻接权重）
 → BiLSTM 长程上下文编码
 → 7 槽位独立 O/B/I + 独立 CRF（逐槽位损失加权）
 → Viterbi 逐槽位解码 → 各字段最长 B-I 段 → raw span → JSON
```

| 层级 | 职责 | 权重 |
| :--- | :--- | :--- |
| 底层 · 特征层 | 纯神经模式下仅字符身份 + 结构标点；规则特征已退出输入路径 | 可学习嵌入 |
| 中层 · 字符 / 微柱层 | 承载原始字符、高频共现、句内相邻顺序 | 长期慢权重 + 短时快权重 |
| 高层 · 概念 / 语法链层 | 7 槽位门控 + 否定门控，承接脉冲推理 | 长期慢权重（睡眠期提炼/修剪） |

- **清醒期**：字符激活累加 → 饱和对数固有兴奋度；资格迹 + 软上限赫布共现；监督 span→槽位强化；未知字符缓冲槽转正。
- **训练**：赫布在线 + 标注头监督（CRF NLL，逐槽位加权），梯度端到端回传嵌入+头；种子 + 轻正则（dropout 0.1 / wd 1e-5）+ lr 衰减稳定可复现。
- **睡眠期**：捷径组块化缩短步数；被跳过连接按引用计数与反例消融分级，否定门控边自动加锁。

---

## 硬件后端

探测优先级：`npu → rocm → cuda → directml → cpu`（见 [`configs/hardware.yaml`](configs/hardware.yaml)）。

- **分块稀疏**：`block_size = 4096`、`Top-K = 64`，规避 $O(N^2)$ 稠密扩容；10 万节点慢权重约 50–100 MB。
- **ROCm 已验证**：Radeon 8060S（`gfx1151`）+ Windows + Python 3.13 用 AMD TheRock 轮子 `torch==2.15.0+rocm10.2.0`（免降级 Python）。
- **性能如实记录**：每步大量小张量算子与 `.item()` 同步，GPU 同步开销主导，**实测并不比 CPU 快**。训练/评测/仪表盘默认强制 CPU；GPU 价值在大 batch 与硬件立意验证。ROCm 与 CPU 稀疏传播数值一致。

---

## 快速开始

### 1. 环境准备

```bash
cd D:\SourceCode\BioChain-Net
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt        # torch>=2.4 / pyyaml / pytest（内核不依赖 NumPy）
.venv\Scripts\pip install opencc                     # 训练金标对齐/评测度量用繁简映射（工具层，非网络输入）
```

- Python 3.10+（实机 3.13.15）。Windows 建议 `set PYTHONUTF8=1`（Git Bash `export PYTHONUTF8=1`）避免中文乱码。

### 2. 纯神经训练 + 评测（当前主线）

```bash
# 逐槽位多标签头 + 赫布权重，raw 输入纯神经默认开启；检查点/结果另存不覆盖
.venv\Scripts\python -m src.pipeline.train_neural \
  --train data/llm_gen/train_street.jsonl \
  --test  data/llm_gen/test_street.jsonl \
  --epochs 6 --backend cpu --seed 42 \
  --ckpt checkpoints/biochain_street_w6.pt \
  --out  data/eval_10k/results_street_w6.json
# --no-priors 做零先验消融；--accum 梯度累积（默认 1）
```

### 3. 批量评测 + 仪表盘数据（按噪声分桶）

```bash
.venv\Scripts\python -m src.pipeline.eval_messy \
  --data data/llm_gen/test_street.jsonl \
  --ckpt checkpoints/biochain_street_w6.pt \
  --out data/eval_10k/results.json
```

### 4. 单条结构化推理

```bash
.venv\Scripts\python -m src.pipeline.extract_recipient \
  --text "收件人：钱学森，电话13910002000，北京市海淀区中关村南大街5号1号楼805室"
```

### 5. 本地可视化仪表盘（固定端口 3000）

```bash
npm install                                            # 首次安装依赖（express / tsx）
npm run dev                                            # tsx server.ts，打开 http://127.0.0.1:3000
```

> 端口固定 **3000**（V2.0 Node/Express `server.ts`，AI Studio 预览兼容）；被占用时停占用进程而非换端口。旧 Python `src/ui/server.py`（8766）已在 V2.0 升级中移除。服务加载评测结果与最新检查点，提供 `POST /api/infer`（旧版参考）与 `POST /api/v2/infer`、`POST /api/v2/sandbox`（V2.0 端到端纯神经实时推理），以及 `/api/v2/overview`、`/api/training_progress`、`/api/last_training` 等端点。

### 6. 验收测试与其他入口

```bash
.venv\Scripts\python -m pytest tests/ -v
.venv\Scripts\python -m src.pipeline.train_online --epochs 2     # 清醒期机制验证
.venv\Scripts\python -m src.pipeline.sleep_cycle                 # 睡眠期提炼
.venv\Scripts\python -m src.data_gen.llm_data_generator --config data/api_config.json --help  # LLM 语料（含街道字段）
```

---

## Python API 与输出契约

```python
from src.pipeline.runtime import BioChainRuntime

rt = BioChainRuntime(default_task="recipient_extraction", force_backend="cpu")
rt.train_online(rt.load_jsonl("data/llm_gen/train_street.jsonl"), epochs=6)
res = rt.extract_recipient("请寄给…的蹇彧，电话13987654321")
print(res.to_contract_dict())
rt.save_checkpoint("checkpoints/biochain_street_w6.pt")
```

标准结构化 JSON 契约（7 字段，输出为 raw 原文正字法）：

```json
{
  "recipient_name": "蹇彧",
  "phone": "13987654321",
  "province": "广东省",
  "city": "深圳市",
  "district": "南山区",
  "street": "粤海街道",
  "detail_address": "高新南一道科技园B座1904室",
  "confidence": { "overall": 0.92, "used_fallback_slow_path": false }
}
```

`street` 为乡级行政街道（望京街道/镇/乡），**有则提取、无则空**；`detail_address` 为街道以下详细路名门牌。直辖市省=市同值。

---

## 目录结构

```text
BioChain-Net/
├── configs/                       # hardware.yaml / network.yaml
├── src/
│   ├── hardware/device_manager.py # 统一硬件探测、跨后端稀疏算子
│   ├── features/
│   │   ├── char_vocab.py          # 动态特征/概念注册表、微柱、缓冲槽
│   │   ├── feature_extractor.py   # pure_mode（默认）：仅字符+结构标点，规则特征退出
│   │   ├── learnable_lexicon.py   # 可学习词表（可消融先验）
│   │   ├── admin_divisions.py     # 全国省市区词典（仅监督记录，非决策）
│   │   └── text_normalizer.py     # 正字法映射（仅训练对齐/评测度量工具层）
│   ├── core/
│   │   ├── slow_memory.py         # 分块稀疏慢权重、资格迹、赫布
│   │   ├── fast_memory.py         # 单句短时快权重（STP）
│   │   ├── hierarchy_net.py       # 三层预激活、多任务挂载、否定门控
│   │   ├── pulse_engine.py        # 门控扩散、k-WTA、不应期、双轨回退
│   │   ├── char_embedding.py      # 可学习字符嵌入（端到端梯度）
│   │   ├── tagging_head.py        # 金标对齐/IO/BIO/逐槽位标签与解码工具
│   │   └── sequence_tagger.py     # BiLSTM+CRF 序列标注头（io/bio/bio_per_slot）
│   ├── tasks/                     # base_task.py / recipient_task.py（7 槽位）
│   ├── consolidation/             # shortcut_finder.py / safe_pruner.py
│   ├── pipeline/                  # runtime / train_neural / eval_messy / extract_recipient / train_online / sleep_cycle
│   ├── data_gen/                  # messy_generator.py / llm_data_generator.py（含街道字段）
│   └── ui/                        # （V2.0 已移除 Python server.py，仅遗留 __pycache__）
├── server.ts                      # V2.0 Node/Express 仪表盘与推理服务（固定端口 3000）
├── server/                        # runtime.ts / v2Audit.ts（运行时快照、里程碑/合规/架构审计）
├── public/dashboard.html          # V2.0 研发验证工作台前端
├── data/                          # 语料与行政区划（见下）
├── tests/test_hardware_and_net.py
├── wheels_gpu/                    # ROCm 离线轮子下载脚本（轮子本体 gitignore）
├── biochain_net.md                # 研发设计文档（权威）
└── requirements.txt
```

---

## 数据资产

**V2.0 现役资产：**

| 路径 | 内容 |
| :--- | :--- |
| `data/recipient_v2_consolidated/train.jsonl` | **现役整合训练集**：98,236 条（omniformat 90k + 地理穷举常驻层 5,936 + 港澳别名 2,300，零泄漏零重复） |
| `data/recipient_v2_geo_exhaustive/` | **地理穷举常驻层（不可丢弃）**：337 地级市推省/省级保真/县级市边界/短简称，含两轮加权增量 |
| `data/recipient_v2_hk_macau_alias/` | 港澳别名与本地电话增广 2,300 条（45 种香港区域 × 8位/+852 全形态；氹仔/半岛/路环 × +853） |
| `data/eval_geo_probe/geo_probe.jsonl` | **全枚举地理探针**（549 条，P0 门禁）：337 城推省 + 省级保真 + 县级市边界 |
| `data/eval_edge_cases/commercial_open_benchmark.jsonl` | 500 条独立开放商业基准（20 桶全形态：乱码字节保真/多行拆分/否定改寄/脱敏全位置等） |
| `data/eval_edge_cases/user_hard_cases.jsonl` | 13 条永久回归硬case（用户实报问题登记制） |
| `data/recipient_v2_preserve_fixed/blind_test.jsonl` | 1,200 条冻结盲测（SHA-256 锁定，严禁定向补训） |
| `data/recipient_v2_commercial_eval/validation_aug.jsonl` | 900 条独立留出集（港澳 600 + 脱敏 300） |
| `data/recipient_v2_omniformat/` | omniformat 全形态训练集 90,000 条 + val 1,600 条 |
| `data/pretrain_corpus_v2/` | M2 预训练语料 ~175MB（公开源可重建，脚本 `src/data/fetch_open_corpora.py`） |

**V1 历史资产：**

| 路径 | 内容 |
| :--- | :--- |
| `data/admin/` | 国家统计局口径省市区 + 港澳台补全 |
| `data/llm_gen/train_street.jsonl` / `test_street.jsonl` | **街道金标语料**：500 条分层拆 351 训 / 149 测（零重叠，13 类噪声，约半数含街道） |
| `data/llm_gen/street_raw_500.json` | 街道语料原始 500 条数组备份 |
| `data/llm_gen/train_2k.jsonl` / `test.jsonl` | qwen4-max 同分布语料（431 / 300，6 字段） |
| `data/train_corpus/train_neural_8k.jsonl` | 8,000 条纯神经训练集（34 省 / 13 类噪声） |
| `data/eval_10k/messy_recipient_10k.jsonl` | 12,000 条测试集（13 类噪声） |
| `data/eval_edge_cases/recipient_edge_cases.jsonl` | 7 条边界集 |
| `data/api_config.json` | **API 密钥与端点（已 gitignore，切勿提交）** |

- 13 类噪声：标准、繁体、繁简混排、emoji、特殊符号、中英混排、全角、省份缺失、区县缺失、错别字、无标点粘连口语、寄件人干扰、否定改寄。
- **语料持久保存**：训练/测试语料与检查点保留供重训对比；新增另存不覆盖。
- 金标恒规范简体；训练对齐用正字法规范流 + 精确 rfind 定位 raw 位置；评测用字符等价度量。
- 可重跑评估输出（`data/eval_10k/results*.json`、`*.png`）已 gitignore。

## 检查点（gitignore）

**V2.0 现役：**

| 产物 | 说明 |
| :--- | :--- |
| `checkpoints/sft_v2_base.pt` | **当前主权重 `be06185a`**：整合 98,236 条 × 4 轮；盲测 99.58% / 留出 100% / 商业 99.2% / 地理探针 99.64% / 硬case 12/13 |
| `checkpoints/sft_v2_base.before_consolidated_20261214.pt` | 上一任主权重 ee7f19be（omniformat）备份 |
| `checkpoints/sft_v2_base_consolidated.pt` | 当前主权重源文件 |
| `checkpoints/sft_v2_base_geofix_probe.pt` / `sft_v2_base_geofix_r2.pt` / `sft_v2_base_hkmacau_r3.pt` | 三轮增量候选对照（r3 硬case 12/13 曾最佳） |
| `checkpoints/pretrain_v2_base_v2.pt` | M2 预训练基座（3,200 步，BPB 8.19→1.55） |
| `checkpoints/sft_v2_base.before_candidate_20261212.pt` / `sft_v2_base_candidate_20261212.pt` | namefull 时代主权重与备份 |

**V1 历史：**

| 产物 | 说明 |
| :--- | :--- |
| `checkpoints/biochain_street_w6.pt` | V1 最佳：逐槽位多标签 + 加权，7 字段 85.7%/51.7% |
| `checkpoints/biochain_perslot_431.pt` | 逐槽位多标签（直辖市修复，6 字段旧数据） |
| `checkpoints/biochain_raw_p3.pt` | 彻底 raw + MLP（76.9%） |
| `checkpoints/biochain_awake.pt` / `biochain_consolidated.pt` | 清醒期 / 睡眠期机制验证 |

仪表盘加载优先级：`street_w6 → mlp_v3 → mlp_small → neural_v2 → neural → consolidated → awake`。检查点含 `arch` 标记与 `compatible()` 护栏，旧架构/旧维度自动跳过不崩溃。

---

## 已知短板与路线图

**当前能力边界（如实）：**

- **直辖市省**：新街道数据上 54%（覆盖稀疏，需补直辖市样本）；架构修复已就位。
- **详细地址**：79.9%，仍有 19 条整段空检；长 span 高多样性。
- **街道有则提取**：85%（无则空 100%）；长生僻街道名（如「吾斯塘博依街道」）漏检。
- **错别字 / 否定代词回指 / 港澳特殊命名**：尚未充分建模。

**演进方向：**

- 补直辖市与长生僻街道训练样本（百炼免费额度耗尽，需手动补或等重置）。
- 地址边界序列建模增强、头容量提升；**不回退正则**。
- 硬件后端实测与昇腾 CANN 迁移；睡眠期定时调度与增量检查点。

---

## 仓库说明

- 公开仓库。`.gitignore` 排除：**API 密钥**、**GPU 离线轮子**（~1.4 GB）、**检查点**、**本地备份**、**可重跑评估输出**、`.venv` / `__pycache__` / `.pytest_cache`。
- 纳入版本库：源码、配置、测试、文档与难以再生的训练/测试语料。
- 权威设计与实测记录见 [`biochain_net.md`](biochain_net.md)。