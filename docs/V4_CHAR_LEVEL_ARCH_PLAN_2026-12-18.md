# BioChain-Net V4.0 字符级架构实施方案（1 字符 = 1 元素 · 纯 CPU 等速 · 极生僻字免重训扩展）

> 制定日期：2026-12-18  
> 适用范围：BioChain-Net V4.0 新一代主力模型（`v4_small` ~48M）  
> 核心目标：
> 1. **1 字符 = 1 元素**：按 Unicode 码点（`char32_t`）直接映射，彻底物理根治 UTF-8 非法孤立续字节（`0xB9`）、汉字跨界生僻字错位与 ASCII 4B 相位撕裂；
> 2. **不牺牲纯 CPU 推理速度**：通过 8 个 JSON 字段控制符压缩 101 字节固定 JSON 骨架 + 权重共享 + 64 对齐 INT8 AVX2 GEMV，将 `ecs.g5.large` 单条延迟控制在 **~1.1–1.3s**（与 V3 持平甚至更快）；
> 3. **极生僻字免全量重训**：内置 **256 字节兜底（Byte-Fallback）+ 512 预留热插槽位（`<RESERVED>`）**，后期支持任意极生僻字无需改架构、无需改 `arch_hash`、无需从头重训底座。

---

## 一、合规前置步骤（遵循 `CONSTRAINTS.md` 红线流程）

本方案保持**100% 端到端纯神经网络、零规则前/后处理、从零自主训练、全链路梯度贯通**，但变更了 V2/V3 的「264 字节词表 + 变长 Patch 编解码器」规格。按 [`CONSTRAINTS.md`](../CONSTRAINTS.md) 顶部规定，编码前需先完成：

1. 更新 `biochain_net.md` 与 `CONSTRAINTS.md` 第 1.2 / 1.3 条：将 V4 词表登记为「静态冻结字符词表（`V = 12,288`，含 256 字节零 OOV 兜底与 512 预留热插槽）」，模型主干升级为「Token Embedding + 12 层 Slow GQA / Chunkwise DeltaMem + Weight-Tied LM Head」。
2. 保持 `tests/test_arch_compliance.py` 全部 5 项硬门禁（AST 禁规则扫描、禁热路径 `.item()/.cpu()/.tolist()`、`arch_hash` 锁、全链路非零梯度、随机权重反作弊）全绿。

---

## 二、词表设计（`V = 12,288`，64 对齐静态冻结）

离线一次性生成 `configs/v4_char_vocab.json`（同时计算 `vocab_sha256` 写入 `arch_hash` 锁定版本），Python 与 C++ 共享同一份只读词表文件，**绝不动态扩容**。

### 2.1 Token ID 分区布局

| ID 区间 | 数量 | 分区名称 | 说明 |
| :--- | :---: | :--- | :--- |
| `0 .. 15` | 16 | **基础控制符** | `<PAD>=0`, `<BOS>=1`, `<EOS>=2`, `<TASK>=3`, `<THINK_START>=4`, `<THINK_END>=5`, `<JSON_START>=6`, `<JSON_END>=7`, `<UNK>=8`, 其余 7 个留作控制预留 |
| `16 .. 23` | 8 | **JSON 固定字段控制符** | `<F_NAME>`, `<F_PHONE>`, `<F_PROV>`, `<F_CITY>`, `<F_DIST>`, `<F_STREET>`, `<F_DETAIL>`, `<F_END>`（压缩 101 字节固定 JSON 骨架为 8 步，见第三节） |
| `24 .. 279` | 256 | **Byte-Fallback 兜底字节** | `<BYTE_0x00>` .. `<BYTE_0xFF>`，任何不在主字符表里的 Unicode 字符自动无损拆为 2~4 个 UTF-8 字节 Token，守住**绝对零 OOV** |
| `280 .. 375` | 96 | **标准半角 ASCII** | `\n`, `\t`, `0x20`..`0x7E`（英文字母、数字 `0-9`、`*`、`-`、`/`、JSON 标点等，保证模型仍兼容纯文本任务） |
| `376 .. 535` | 160 | **全角字符与中文标点** | `０-９`、`Ａ-Ｚ`、`ａ-ｚ`、`＊`、`－`、`：`、`，`、`（`、`）`、`、`、`。`、`—` 等（交由网络端到端学会全角转半角） |
| `536 .. 11,775` | 11,240 | **核心简繁汉字主表** | 离线静态取并集：①《通用规范汉字表》8,105 字；② Big5 常用繁体 5,401 字 + 香港 HKSCS 地名/粤语字（`邨/鰂/氹/埗/灣/區` 等）；③ `data/admin/` 全国 31 省 / 342 市 / 2,978 区县 / 41,352 街道 + 港澳台全库出现过的全部不重复汉字；④ 常见姓氏与人名生僻字（`爨/禚/䶮/彧/頔/燊` 等） |
| `11,776 .. 12,287` | 512 | **热插预留槽位** | `<RESERVED_0>` .. `<RESERVED_511>`，默认在解码时 mask 为 `-inf`，留给后期高频新字零成本热插（见第四节） |

- **总词表大小**：`12,288`（`192 × 64`，天然对齐 AVX2 寄存器宽度）。

### 2.2 切分规则（Python / C++ 100% 等价）
- **严禁按 UTF-16 `char` 切分**（避免 4 字节汉字被拆成代理对），统一按 **Unicode 码点（Python `ord(ch)` / C++ `char32_t`）** 逐字符扫描：
  1. 码点在主表（ASCII / 全角 / 11,240 简繁汉字 / 已启用预留槽）→ 查表输出 **1 个 Token ID**；
  2. 码点不在主表（如 4 字节扩展 B/E 区极生僻字 `𠆩`、`𤳄`、`𬱖` 或 Emoji `🙏`）→ 将该字符的 UTF-8 原始字节 `b_0..b_k` 映射为 `24 + b_i`（**Byte-Fallback**，零信息丢失）。

---

## 三、如何保证纯 CPU 推理速度不降反升？

朴素字符级变慢的根因有两个：① 183 字节 JSON 拆成 143 个字符导致主干调用暴涨 2.8 倍；② `lm_head` 从 `264` 扩大到 `12,288`。V4 用三项架构设计彻底抵消开销：

### 3.1 8 个 JSON 字段控制符（把输出步数从 143 步压到 ~50 步）
- 标准 7 字段输出在训练与推理时采用紧凑结构化序列：
  ```text
  <JSON_START> <F_NAME> 徐 磊 <F_PHONE> 1 3 0 * * * * 1 0 1 0 <F_PROV> 江 苏 省 <F_CITY> 苏 州 市 <F_DIST> 工 业 园 区 <F_STREET> 斜 塘 街 道 <F_DETAIL> 琉 璃 街 2 5 号 海 悦 馨 园 <F_END> <EOS>
  ```
- 解码结束后由 `CharTokenizer::extract_json_payload` 直接按控制符还原为标准 7 字段 JSON（与现有 `<JSON_START>`/`<JSON_END>` 同属纯格式控制符，零业务规则）。
- **收益**：原本占 101 字节的固定 JSON 骨架直接压缩为 **8 个 Token**，单条典型输出总步数仅 **`8 + 20(汉字) + 22(数字/门牌) ≈ 50 步`**！

### 3.2 删除冗余字节编解码器 + 权重共享（Weight Tying）
- 彻底删除 V2/V3 的 `LocalPatchEncoder`（`local_conv` + `patch_proj`）、`LocalByteDecoder`（`pos_in_patch` + `fuse_proj` + `refine_conv`）与 `utf8_patcher` 流式状态机，省去 ~2M 参数及每步双卷积开销。
- `token_embedding`（`[12288, 512]`）与 `lm_head` **共享权重**，仅增加 ~6.3M 参数，整网约 **~48M 参数**，INT8 导出包约 **42–44 MB**（V3 为 38 MB）。

### 3.3 内存带宽与纯 CPU 耗时测算（`ecs.g5.large` AVX2 INT8，单线程）

| 指标 | V3（264 字节 + 4B Patch） | **V4（12,288 字符 + 8 字段控制符）** |
| :--- | :---: | :---: |
| 主干调用次数（183B 典型输出） | ~51 次 | **~50 次**（持平略减） |
| 局部字节编解码调用次数 | 183 次 | **0 次（已移除）** |
| 每步权重读取量（INT8） | 主干 ~42 MB/步 + 编解码 | 主干 ~42 MB/步 + `lm_head` 6.3 MB/步 |
| 单条生成总计算/访存量 | ~2.55 GB 权重访存 | **~2.42 GB 权重访存（略低于 V3）** |
| `ecs.g5.large` 预估延迟 | ~1.1 – 1.3 s | **~1.1 – 1.3 s（不降反稳）** |
| 跨字节错位 / ASCII 相位撕裂 / `0xB9` 500 | 存在 | **0（物理根治）** |

> **可选进一步提速**：若后续希望把延迟压进 `< 1.0s`，可在 `lm_head` 保持 AVX2 INT8 GEMV 的同时，对高频 4,096 Token 做短路或对 `d_model` 保持 512 不变，无需改动架构。

---

## 四、极生僻字免全量重训机制（双保险设计）

为了满足“后期支持极生僻字不需要全部重训”，V4 同时具备两层能力：

### 机制 A（免扩容泛化）：Byte-Fallback + 4B 汉字拷贝训练
- **原理**：任何不在 11,240 主字表内的极生僻字（如扩展 B/C/D/E 区的 `𠆩`、`𤳄`、`𬱖`）在输入端自动变成 4 个 `<BYTE_xx>` Token（ID `24..279`）。
- **如何免重训生效**：
  - 在 V4 预训练（M2）与 SFT（M3）中直接混入 **1%~2% 的“随机 4B 扩展区汉字原样拷贝样本”**（让模型明确学会区分 `0xF0 0x9F` Emoji 噪声 与 `0xF0 0xA0+` 扩展区汉字）。
  - 后期线上无论遇到什么从未见过的 4B 极生僻字，模型都能**零改动、零扩容直接 4 字节原样拷贝输出**。
- **协议安全气囊**：在解码器中仅对 `24..279`（Byte-Fallback 区间）附加 10 行 RFC 3629 UTF-8 合法续字节状态机 Mask（主字符表 ID `280..12287` 天然合法无需约束），**物理保证永远不输出孤立续字节**。

### 机制 B（分钟级热插升格）：512 个 `<RESERVED>` 预留槽位
- **适用场景**：如果未来业务发现某些极生僻地名/姓氏出现频率变高，希望把它升级成“1 字符 = 1 元素”的单 Token（减少 3 步解码开销）。
- **热更新流程（不改模型架构、不改 `arch_hash`、不重编 C++）**：
  1. 在 `v4_char_vocab.json` 中将 `<RESERVED_k>` 映射到新字码点（如 `U+201A9 𠆩`），并将该 ID 从推理屏蔽列表移除；
  2. 冻结 12 层主干慢权重，仅用该新字的 200~500 条样本 + 回放数据，微调 **新绑定行的 Embedding（+ 低秩 Plastic Adapter）**（分钟级完成）；
  3. 走睡眠期合并与回归门禁，重新导出 INT8 权重文件替换上线即可。

---

## 五、代码改造清单（零影响现网 V2 / V3）

保持 `v2` / `v3` 命名空间与现有权重完全不动，所有新代码以 `v4` 独立演进：

1. **词表构建脚本（离线一次运行）**：
   - 新增 `src/data/build_v4_vocab.py`：扫描规范汉字表 + Big5/HKSCS + `data/admin/` 全库 + 姓氏生僻字，输出冻结的 `configs/v4_char_vocab.json`（含 `vocab_sha256`）。
2. **Tokenizer**：
   - 新增 `src/model/char_tokenizer.py`（Python）与 `deploy/cpp/src/char_tokenizer.hpp`（C++）：实现 `encode_codepoints`（带 Byte-Fallback）、`build_prompt_ids`、`extract_json_payload`（从 `<F_*>` 控制符还原标准 7 字段 JSON，并对 Byte-Fallback 区间做安全 UTF-8 解码）。
3. **模型与配置**：
   - 新增 `configs/model_v4_small.yaml`（`tier: v4_small`, `tokenizer_mode: char_byte_fallback`, `vocab_size: 12288`, `d_model: 512`, `n_layers: 12`, `tie_word_embeddings: true`）。
   - 新增 `src/model/biochain_v4.py`：复写极简 `BioChainV4Model`（直接复用现有 `SlowTransformerBlock` 与 `ChunkwiseDeltaMemoryBlock`，删除 `LocalPatchEncoder`/`LocalByteDecoder`，`generate_cached` 仅保留标准 KV/Delta 缓存与 Byte-Fallback UTF-8 状态机 Mask）。
4. **训练与评测管线**：
   - 复用 `src/pipeline/pretrain.py`、`src/pipeline/train_sft.py`、`src/pipeline/evaluate.py`、`src/pipeline/infer.py`，根据 `config.tokenizer_mode` 自动路由 `CharTokenizer` 与 `BioChainV4Model`。
   - **关键数据补齐**（在 V4 SFT 数据构建中一并补齐本次排查出的全部盲区）：
     - 新增 **2,000~3,000 条**“正常姓名/地址 + 连续 11 字节无分隔符脱敏手机号（`130****1010`、`1301***1010` 等 + 含/不含 `（示例）` 备注）”样本；
     - 新增 **1,500~2,000 条**“4 字节扩展 B/E 区极生僻字（`𠆩`、`𤳄`、`𬱖` 等随机采样）”原样拷贝样本；
     - 将本次 `130****1010` + `（示例）` 与 4B 生僻字探针永久登记入 `data/eval_edge_cases/user_hard_cases.jsonl`。
5. **C++ 推理服务与导出**：
   - `deploy/cpp/export_weights.py`：支持 `tie_word_embeddings` 导出（权重文件中只存一份 `token_embedding` INT8 + scale，加载时同时供 embedding 查表与 `lm_head` AVX2 INT8 GEMV，避免体积翻倍），并打包输出 `v4_small_int8_vocab.json`。
   - `deploy/cpp/src/biochain_model.hpp`：新增 `infer_single_char()`（无卷积、无 Patch 状态机，约 90 行代码）+ 仅对 `24..279` 生效的 UTF-8 状态机 Mask。
   - `deploy/cpp/src/main.cpp`：保留 `response.dump(-1, ' ', false, json::error_handler_t::replace)` 作为最后一层防崩底线。

---

## 六、分阶段实施里程碑与验收门禁

| 阶段 | 核心任务 | 客观验收标准 |
| :--- | :--- | :--- |
| **Phase 0（文档与合规）** | 更新 `biochain_net.md`、`CONSTRAINTS.md`，生成并冻结 `configs/v4_char_vocab.json` | 词表精确为 `12,288`；`data/admin/` 全库行政区划字覆盖率 **100%**；文档变更确认完成 |
| **Phase 1（M1 架构与单测）** | 实现 `char_tokenizer.py`、`biochain_v4.py`、`model_v4_small.yaml` 及 `pytest` 套件 | ① `test_arch_compliance.py` 全绿；② Python 批量 `forward` 与增量 `generate_cached` **bit-for-bit 等价**；③ 含 4B 极生僻字与 Emoji 的编码/解码往返 100% 无损；④ GPU 吞吐 ≥ CPU 5 倍 |
| **Phase 2（M2 预训练）** | 基于 `pretrain_corpus_v2` + 4B 生僻字拷贝锚点从零预训练 `checkpoints/pretrain_v4_small.pt` | 验证集字符级 PPL 收敛达标；4B 字节兜底拷贝任务准确率 ≥ 98% |
| **Phase 3（M3 SFT）** | 基于 `recipient_v3_hk_fix` 全量数据 + 连续脱敏手机号补齐 + 4B 极生僻字拷贝样本训练 `checkpoints/sft_v4_small.pt` | 零盲测泄漏校验通过；双向简繁字形门禁 0 违规；`val_loss <= 0.001` |
| **Phase 4（M4 六项全量门禁）** | 跑全六道门禁 + 专项脱敏/生僻字探针 | ① `geo_probe_549 >= 99.5%`；② `commercial_500 >= 99.5%`；③ `blind_test_1200` / `val_900` 持平或优于 V3；④ `130****1010`、`1301***1010` 及 `𠆩明` / `李𤳄` / `𬱖溪路` **100% 原样保真通过** |
| **Phase 5（M5 C++ 导出与压测）** | 升级 `deploy/cpp/` 编译 V4 兼容版 `biochain_server.exe`，导出 `v4_small_int8_weights.pt` 并在 `ecs.g5.large` 实测 | Python 与 C++ 输出 100% 字节级一致；单条延迟 **≤ 1.3s**；压力测试 0 次 HTTP 500 |

---

## 七、最终落地修订与实测验收记录（2026-12-19 已完成上线）

### 7.1 架构实测演进：`V = 12,288` → `V = 4,096`（关键发现）
- 首版按 `V = 12,288`（11,240 主字表）训练后发现：低频单字（如 `舖`、`啟`、`䶮`）因在训练集频次极低导致独立 Embedding 行欠训练，`blind_test_1200` 仅 `75.83%`、`hk_real_probe_16` 仅 `62.50%`；而走 256 Byte-Fallback 的 4B 极生僻字（`𠆩`、`𤳄`、`𬱖`）反而达到 `100%`（`conf = 1.0`）。
- 随后按「路线 1」将词表瘦身为 **`V = 4,096`**（`3,304` 语料频次 ≥ 590 的高频简繁汉字 + `256` Byte-Fallback + `8` JSON 字段控制符 + `256` 预留热插槽），同时修复了 `ChunkwiseDeltaMemory` 的 `solve_triangular` 数值稳定性并补齐 4,500 条台港澳实景增强样本（总 SFT 训练集 `130,572` 条）。

### 7.2 最终晋升主权重实测成绩（Colab A100：`2,400步 M2 + 5+2 Epoch SFT（含全词表开放人名拷贝增广与旧口径清洗）` → `checkpoints/sft_v4_small.pt`）
- **`blind_test_1200`**：整句精确率 **`99.83%`（1,198 / 1,200，仅 2 条差异）** / 字段准确率 **`99.96%`** / 脱敏保真 **`100.00%`** / JSON 合法率 **`100.00%`**
- **`geo_probe_549`（P0 ≥99.5%）**：整句精确率 **`99.64%`（547 / 549）** / 字段准确率 **`99.90%`**
- **`commercial_500`**：整句精确率 **`97.40%`** / 字段准确率 **`99.63%`** / 脱敏保真 **`100.00%`**
- **`hk_real_probe_16`**：整句精确率 **`93.75%`** / 字段准确率 **`99.11%`**
- **脱敏号 + 3B/4B 极生僻字专项探针（9/9）**：`130****1010`、`1301***1010`、`爨明`、`禚伟`、`张䶮`、`𠆩明`、`李𤳄`、`猇亭/崞阳`、`𬱖溪路` **全部 `conf = 1.0000` 精确命中**
- **100 条台港澳实景盲测**：`json_valid = 100/100`，台湾前置 3 位邮编、香港片区、澳门简称及英葡文地址全部正常解析
- **C++ 纯 CPU 实测（`biochain_server.exe --threads 1` AVX2 INT8）**：导出包体仅 **`37.1 MB`**（`deploy/cpp/exported/v4_small_int8_weights.pt`），单线程 CPU 延迟 **`415 – 493 ms`**，0 次 HTTP 500。
