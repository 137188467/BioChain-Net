# BioChain-Net · 类脑动态脉冲联想与结构化提取网络

> 一种区别于纯反向传播大模型的**类脑局部学习 + 脉冲推理**架构：模拟神经元激活、突触可塑性、语义预激活与突触修剪，支持持续生长与知识提炼。
> **中文快递收件人信息结构化提取**只是验证场景，核心是类脑网络本身。

**核心立意（不可妥协）：** 识别决策层（字段切分）必须由网络激活与学习到的突触权重驱动，**禁止用正则表达式或硬编码词表做切分决策**。词表 / 行政区划仅作为 `innate_priors` 先验注入网络。底层预处理（繁简归一、emoji 清洗）与语料生成工具允许用规则，决策层不行——宁可短期精度低，也要守住纯神经立意。

---

## 当前状态（如实记录，2026-12-10）

纯神经决策层已移除全部正则 / 词表解码，替换为可学习字符级槽位标注头 `SlotTaggingHead`（现为单隐层 MLP）。当前能力边界如下，**均为实机实测、非设计预估**：

| 阶段 | 训练规模 | 字段级准确率 | 整句通过率 | 详细地址 |
| :--- | :--- | :--- | :--- | :--- |
| 纯神经基线（线性头） | 8,000 × 1 轮 | 54.0% | 0.0% | 0.0% |
| MLP 小批 + 同分布留出验证 | 431 × 3 轮 | **60.2%** | 9.7% | 31.7% |
| MLP 全量重训 v3 | 786 × 4 轮 | 58.3% | 7.3% | — |

- **结论：** 扩量 + 加轮未带来提升，瓶颈在**神经特征 / 头容量与地址边界表达**，而非数据量。提升路径是增强特征与头容量，**而非回退正则**。
- 姓名 / 电话已具相当神经判别力（基线即 83.7% / 87.4%）；**长 span、高多样性的详细地址边界**与整句通过率是当前最大短板。
- 早期规则版曾在 12,000 条上达字段 97.6% / 整句 91.1%，但**违反纯神经立意，已整体移除**，其成绩不代表网络能力。
- 最近一次训练状态见 [`data/training_progress.json`](data/training_progress.json)：`done`，786 样本 × 4 轮，3,144 头步，活跃突触 37,430。

完整设计、算法推导、缺陷修复闭环与万条实测详见 **[研发设计文档 `biochain_net.md`](biochain_net.md)**。

---

## 核心特性

- **三层层级抽象 + 双权重存储**：特征层 / 字符·微柱层 / 概念·语法链层；长期慢权重（赫布）+ 短时快权重（STP）。
- **两阶段脉冲推理**：输入阈下预激活构建优先子图 → 指令门控 + k-WTA 侧抑制扩散 → 不应期防死循环 → 下行原序还原；低置信触发慢思考双轨回退。
- **睡眠期知识提炼**：多路径跨步捷径发现 + 三级安全修剪（噪音边删除 / 高复用积木降级 / 否定门控边加锁），修剪前强制反例回归校验。
- **纯神经可学习解码头**：24 维神经特征 → MLP（88→64→7）softmax 读出六槽位边界，监督交叉熵训练，随检查点持久化。
- **领域无关内核 + 插件化任务**：`src/tasks/` 继承 `BaseTaskAdapter` 或零样板 `GenericRegexSlotTask` 即可挂载新领域（医疗、票据、工单…），共享词表与否定门控记忆。
- **统一硬件抽象**：`DeviceManager` 自动探测 NPU → ROCm → CUDA → DirectML → CPU，上层网络与任务代码零改动。
- **全国行政区划覆盖**：34 省级（含港澳台）/ 350 市 / 3027 区县 / 3086 个三级组合。
- **本地可视化仪表盘**：标准库 `http.server`，无第三方 Web 依赖；指标卡、字段 / 噪声 / 地区分桶、样本明细探查、实时识别测试。

---

## 架构概览

| 层级 | 神经元类型 | 职责 | 权重 |
| :--- | :--- | :--- | :--- |
| 底层 · 特征层 | 笔画复杂度、偏旁、字频、数字 / 符号、姓氏、区划后缀、可学习词表先验 | 为所有字符（含生僻字）打并行特征标签 | 静态先验 + 无监督统计 |
| 中层 · 字符 / 微柱层 | 具体汉字神经元（高频字扩展为多细胞微柱） | 承载原始字符、高频共现连接、句内相邻顺序 | 长期慢权重 + 短时快权重 |
| 高层 · 概念 / 语法链层 | `[人名槽位]` `[电话槽位]` `[省市区]` `[否定门控]` 等 | 跨实例提炼的永久思维链，承接脉冲推理并下行还原 | 长期慢权重（睡眠期提炼 / 修剪） |

- **清醒期**：字符激活累加 → 饱和对数固有兴奋度；时间资格迹 + 软上限赫布共现更新；底层特征自下而上桥接；未知字符先入缓冲槽再转正，避免灾难性遗忘。
- **推理**：预激活子图 + 快权重焊通陌生实体（生僻名 / 随机手机号）→ 门控调度槽位 → k-WTA 受限扩散 → 抽象层合龙下行回填 → 不应期停机。
- **睡眠期**：捷径组块化缩短推理步数；被跳过连接按全局引用计数与反例消融分级处理，否定门控边经校验自动加锁保护。

---

## 硬件后端

探测优先级：`npu → rocm → cuda → directml → cpu`（见 [`configs/hardware.yaml`](configs/hardware.yaml)）。

- **分块稀疏**：`block_size = 4096`、`Top-K = 64`，预分配功能分区规避 $O(N^2)$ 稠密矩阵动态扩容；10 万节点慢权重仅约 50–100 MB。
- **算子兼容**：仅用 `matmul / topk / gather / scatter / one_hot` 等各后端高度优化的标准算子。
- **ROCm 已验证**：本机 Radeon 8060S（`gfx1151`）+ Windows + Python 3.13 用 AMD TheRock 多架构轮子 `torch==2.15.0+rocm10.2.0`（免降级 Python），`DeviceManager` 自动绑定 `rocm`。
- **性能如实记录**：本架构每步含大量小张量算子与 `.item()` 同步，GPU 同步开销主导，**实测并不比 CPU 快**（验收套件 GPU 8:53 vs CPU 24s）。GPU 价值在大 batch / 大矩阵与硬件立意验证；万条评测以 CPU 兜底跑速更佳。ROCm 与 CPU 稀疏传播数值一致。

---

## 快速开始

### 1. 环境准备

```bash
cd D:\SourceCode\BioChain-Net
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt        # torch>=2.4 / pyyaml / pytest（内核不依赖 NumPy）
.venv\Scripts\pip install opencc                     # 可选：繁简归一；缺失则退化为恒等，仅影响繁体类样本
```

- Python 3.10+（实机 3.13.15）。默认 CPU 版 PyTorch 即可跑通全部功能；装好 `torch_npu` / ROCm / `torch-directml` 后自动切换加速后端。
- Windows GBK 控制台建议先设 `set PYTHONUTF8=1`（Git Bash 下 `export PYTHONUTF8=1`），避免中文 JSON 乱码。
- 下文命令以 `.venv\Scripts\python` 为例；激活虚拟环境后可直接用 `python`。

### 2. 纯神经训练 + 评测（当前主线）

```bash
# 训练标注头 + 赫布权重，并在已保存测试集上如实评测；检查点 / 结果另存新文件，不覆盖旧资产
.venv\Scripts\python -m src.pipeline.train_neural \
  --train data/train_corpus/train_neural_8k.jsonl \
  --test  data/eval_10k/messy_recipient_10k.jsonl \
  --epochs 1 --backend cpu \
  --ckpt checkpoints/biochain_neural.pt \
  --out  data/eval_10k/results_neural.json
```

### 3. 万条不规范语料批量评测（按噪声 / 地区分桶）

```bash
.venv\Scripts\python -m src.pipeline.eval_messy \
  --data data/eval_10k/messy_recipient_10k.jsonl \
  --train-count 600 --epochs 2 \
  --out data/eval_10k/results.json
# 或加载已训检查点直接评测：--ckpt checkpoints/biochain_mlp_v3.pt
```

### 4. 单条结构化推理

```bash
.venv\Scripts\python -m src.pipeline.extract_recipient \
  --text "收件人：钱学森，电话13910002000，北京市海淀区中关村南大街5号1号楼805室"
```

### 5. 本地可视化仪表盘（固定端口 8766）

```bash
.venv\Scripts\python -m src.ui.server --port 8766      # 打开 http://127.0.0.1:8766
```

> 端口固定 **8766**（用户要求，不再变动）；被占用时停占用进程而非换端口。界面加载 `data/eval_10k/results.json`，并提供 `POST /api/infer` 实时识别。

### 6. 验收测试

```bash
.venv\Scripts\python -m pytest tests/ -v               # M1–M4 全流程 + 跨领域任务扩展
```

### 7. 其他入口

```bash
# 清醒期在线训练 / 睡眠期提炼（机制验证流水线，仍保留）
.venv\Scripts\python -m src.pipeline.train_online --epochs 2
.venv\Scripts\python -m src.pipeline.sleep_cycle

# LLM 语料扩量（百炼免费模型，工作空间专属端点；密钥见 data/api_config.json，已 gitignore）
.venv\Scripts\python -m src.data_gen.llm_data_generator --config data/api_config.json --help
```

---

## Python API 与输出契约

```python
from src.pipeline.runtime import BioChainRuntime

rt = BioChainRuntime(default_task="recipient_extraction")
rt.train_online(rt.load_jsonl("data/train_corpus/recipient_train.jsonl"), epochs=2)
res = rt.extract_recipient("请寄给…的蹇彧，电话13987654321")
print(res.to_contract_dict())
rt.save_checkpoint("checkpoints/biochain_awake.pt")
```

标准结构化 JSON 契约：

```json
{
  "recipient_name": "蹇彧",
  "phone": "13987654321",
  "province": "广东省",
  "city": "深圳市",
  "district": "南山区",
  "detail_address": "高新南一道科技园B座1904室",
  "confidence": { "overall": 0.92, "used_fallback_slow_path": false }
}
```

跨领域新任务零样板挂载（完整范例见 `tests/test_hardware_and_net.py::test_extensibility_custom_medical_task_on_same_core`）：继承 `BaseTaskAdapter` 或声明 `GenericRegexSlotTask(slot_specs=[SlotRuleSpec(...)])`，复用赫布学习、k-WTA 扩散、双轨回退与睡眠期三级修剪。

---

## 目录结构

```text
BioChain-Net/
├── configs/
│   ├── hardware.yaml              # 后端优先级、CPU 线程、分块 / Top-K / 显存红线
│   └── network.yaml               # 三层维度、赫布 / 脉冲 / 睡眠提炼超参
├── src/
│   ├── hardware/device_manager.py # 统一硬件探测、张量迁移、跨后端稀疏算子
│   ├── features/
│   │   ├── char_vocab.py          # 动态特征 / 概念注册表、微柱与缓冲槽
│   │   ├── feature_extractor.py   # 笔画 / 字频 / 生僻字 / 数字 / 角色 / 否定特征
│   │   ├── learnable_lexicon.py   # 可学习词表（先验注入，非决策）
│   │   ├── admin_divisions.py     # 全国省市区词典（含港澳台、县级市补全）
│   │   └── text_normalizer.py     # 全角→半角、emoji 清洗、繁简归一（可选 OpenCC）
│   ├── core/
│   │   ├── slow_memory.py         # 分块稀疏慢权重、资格迹、赫布更新
│   │   ├── fast_memory.py         # 单句短时快权重（STP）与位置偏置
│   │   ├── hierarchy_net.py       # 三层前向预激活、多任务挂载、否定门控
│   │   ├── pulse_engine.py        # 门控脉冲扩散、k-WTA、不应期、双轨回退
│   │   └── tagging_head.py        # 纯神经字符级槽位标注头（MLP 读出）
│   ├── tasks/
│   │   ├── base_task.py           # BaseTaskAdapter / TaskRegistry / 声明式模板
│   │   └── recipient_task.py      # 收件人结构化提取任务插件
│   ├── consolidation/
│   │   ├── shortcut_finder.py     # 多路径统计与跨步捷径生成
│   │   └── safe_pruner.py         # 引用计数、反例校验、三级安全修剪
│   ├── pipeline/
│   │   ├── runtime.py             # 多任务装配、评测、检查点持久化引擎
│   │   ├── train_neural.py        # 纯神经训练 + 评测入口（主线）
│   │   ├── eval_messy.py          # 万条不规范语料分桶评测
│   │   ├── extract_recipient.py   # 单条结构化 JSON 推理接口
│   │   ├── train_online.py        # 清醒期在线训练
│   │   └── sleep_cycle.py         # 睡眠期提炼与安全修剪
│   ├── data_gen/
│   │   ├── messy_generator.py     # 13 类噪声 × 34 省合成语料生成器
│   │   └── llm_data_generator.py  # 百炼免费模型语料扩量（stdlib urllib）
│   └── ui/
│       ├── server.py              # 本地仪表盘服务（固定端口 8766）
│       └── dashboard.html         # 指标 / 分桶 / 样本探查 / 实时识别
├── data/                          # 语料与行政区划（见下）
├── tests/test_hardware_and_net.py # M1–M4 验收 + 跨领域扩展测试
├── wheels_gpu/                    # ROCm 离线轮子下载脚本（轮子本体 gitignore）
├── biochain_net.md                # 研发设计文档（权威）
└── requirements.txt
```

---

## 数据资产

| 路径 | 内容 |
| :--- | :--- |
| `data/admin/` | 国家统计局口径省市区（31 省 / 342 市 / 2978 区县）+ 港澳台手动补全 |
| `data/train_corpus/recipient_train.jsonl` | 14 条收件人混合样本（机制验证） |
| `data/train_corpus/train_neural_8k.jsonl` | 8,000 条纯神经训练集（34 省 / 13 类噪声 / 种子 777） |
| `data/eval_10k/messy_recipient_10k.jsonl` | 12,000 条测试集（13 类噪声均匀分布，金标恒为规范简体） |
| `data/eval_edge_cases/recipient_edge_cases.jsonl` | 7 条边界集（复姓 / 生僻名 / 寄收混淆 / 否定改寄 / 粘连口语） |
| `data/llm_gen/` | 百炼 LLM 扩量语料（`train_2k` / `test` / `train_combined_v3`(786) / `test_combined_v3`(337) 等，另存不覆盖） |
| `data/bailian_free_models.csv` / `.json` | 百炼免费模型清单 |
| `data/api_config.json` | **API 密钥与端点（已 gitignore，切勿提交）** |

- 13 类噪声：标准、繁体、繁简混排、emoji、特殊符号、中英混排、全角、省份缺失、区县缺失、错别字、无标点粘连口语、寄件人干扰、否定改寄。
- **语料持久保存**：训练 / 测试语料与检查点须保留，供改模型后重训对比；新增另存新文件，不覆盖旧资产。
- 可重跑的评估输出（`data/eval_10k/results*.json`、`*.png`）已 gitignore，仅保留输入语料。

## 检查点（gitignore）

| 产物 | 说明 |
| :--- | :--- |
| `checkpoints/biochain_awake.pt` | 清醒期：词表 / 特征 / 概念、稀疏突触三表、路径记录、任务词典 |
| `checkpoints/biochain_consolidated.pt` | 睡眠期：捷径安装 + 三级修剪后快照 |
| `checkpoints/biochain_neural.pt` | 纯神经基线（线性头） |
| `checkpoints/biochain_mlp_small.pt` / `biochain_mlp_v3.pt` | MLP 小批验证 / 全量 v3 |

仪表盘加载优先级：`mlp_v3 → mlp_small → neural_v2 → neural → consolidated → awake → 现场训练`。检查点含 `arch` 标记与 `compatible()` 护栏，旧线性 / 旧维度检查点自动跳过不致崩溃。

---

## 配置要点

- [`configs/hardware.yaml`](configs/hardware.yaml)：后端优先级、`cpu_threads = 12`、`block_size = 4096`、`top_k_synapses = 64`、`vram_soft_limit_mb = 12288`。
- [`configs/network.yaml`](configs/network.yaml)：微柱宽度 4、缓冲槽 512、转正阈值 3；赫布 `hebb_lr = 0.22`、资格迹 `trace_gamma = 0.72`、`w_max = 2.0`；脉冲 `kwta_k = 12`、`firing_threshold = 0.42`、`refractory_steps = 4`、`slow_fallback_threshold = 0.68`；睡眠 `shortcut_min_support = 2`、`eval_drop_tolerance = 0.01`、`ltd_decay_factor = 0.40`。

---

## 已知短板与路线图

**当前能力边界（真实短板，非调参可解）：**

- **详细地址边界**：长 span、高多样性，仅靠现有神经特征 + 头容量不足以学会（纯神经基线地址 0%）。
- **错别字**：形近 / 音近错字还原需模糊纠错层（字符相似度词典 + 语言模型重打分），现有内核不具备。
- **否定改寄**：代词回指（“不要寄给**她**了”）尚未建模。
- **港澳 / 海南**：特别行政区堂区、省直辖县级市等非常规命名覆盖不足。

**演进方向：**

- 增强神经特征与读出头容量、增加训练轮数（优先 LLM 扩量），**不回退正则**。
- 落地三因子监督调制锚定槽位边界；验证高频功能字多细胞微柱对串轨的物理隔离。
- 硬件后端实测：ROCm / DirectML 算子数值一致性与单步耗时复测，启动昇腾 CANN 迁移。
- 工程化：睡眠期定时调度与增量检查点合并；多任务共享词表容量压力测试。

---

## 仓库说明

- 公开仓库。`.gitignore` 已排除：**API 密钥**（`data/api_config.json`、`bailian-apiKey-*.csv`）、**GPU 离线轮子**（`wheels_gpu/*.whl`、`*.tar.gz`，约 1.4 GB）、**检查点**、**本地备份**、**可重跑评估输出**、`.venv` / `__pycache__` / `.pytest_cache`。
- 纳入版本库：源码、配置、测试、文档与难以再生的训练 / 测试语料。
- 权威设计与实测记录见 [`biochain_net.md`](biochain_net.md)。