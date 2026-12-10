# 数据生成交接说明（供并行智能体执行）

> 目的：为 BioChain-Net 收件人提取模型补充**错别字(typo)**与**直辖市**训练样本，攻克当前短板
> （typo 类整句 0%、直辖市省 54%）。本文件自包含：提示词、输出路径/格式、命令、验收、交接齐全。
> 主会话已停止自己的生成，避免额度/文件冲突。**请勿覆盖已有文件，新增另存。**

当前最佳基线（对比用）：`checkpoints/biochain_street_w6.pt`，在 `data/llm_gen/test_street.jsonl`(149 条) 上
**85.7% 字段 / 51.7% 整句**（7 字段）。**评测集 test_street 保持不变**，只增广训练集。

---

## 一、模型与端点

- 配置文件：`data/api_config.json`（含 `base_url` 工作空间专属端点 + `api_key`）。**密钥勿写入代码/文档/提交。**
- **可用模型（有免费额度）**：`qwen3.8-flash`（快，推荐）、`deepseek-v4.1-flash`、`qwen3.7-plus`、`qwen3.8-max`、`glm-5.4`、`kimi-k3.1-pro`、`MiniMax-M2.5` 等（见 `data/bailian_free_models.csv`）。
- **已删除/无额度**：`qwen4-max`（额度耗尽）、`decision-model`（400 不可用）。勿用。
- 建议 `--batch-size 5`（batch10 易慢/挂起）、`--timeout 90`、`--retries 2`。
- 额度探针记录：`data/llm_gen/_model_quota_probe.json`。

## 二、生成提示词（与文件路径分开，见第三节）

### System 提示词（固定）

```
你是中文快递收件人信息结构化提取的测试语料生成器。请生成真实、多样、口语化的不规范收件人寄件文本，并给出对应的规范简体金标字段。覆盖全国所有省级行政区（含自治区、特别行政区、台湾省），地址要真实合理（省市区+详细街道门牌）。噪声类型须多样：繁体/繁简混排、emoji表情、特殊符号、中英混排、全角字符、省份或区县缺失、错别字、无标点粘连口语、寄件人干扰、否定改寄（不要寄给X改寄给Y）。地址含乡级行政街道（如望京街道/某某镇/乡）时 street 填该街道规范简体名、detail_address 填街道以下详细路名门牌；无乡级街道时 street 置空、detail_address 含完整详细地址。约半数样本含乡级街道（street 非空）。金标一律用规范简体；缺失字段金标置空字符串；电话号码为11位且以1开头。严格只输出 JSON 数组，不要任何解释或 Markdown 代码块。
```

### User 提示词模板（{n} 换每批条数）

```
请生成 {n} 条样本，JSON 数组，每个元素字段如下：
{"text":"不规范原始文本","category":"噪声类别(standard/traditional/trad_simp_mix/emoji/special_symbols/english_mix/fullwidth/incomplete_province/incomplete_district/typo/glued_colloquial/sender_interference/negation_override)","recipient_name":"规范简体姓名","phone":"11位手机号","province":"省级(规范简体)","city":"地级市(直辖市填市名)","district":"区县(缺失则空串)","street":"乡级行政街道(望京街道/镇/乡,无则空串)","detail_address":"街道以下详细路名门牌(规范简体)"}
要求：地区尽量分散不重复；姓名含常见名与生僻名/复姓；text 必须真的体现该 category 的噪声；金标字段必须能从 text 推断或还原（错别字类金标为正确字）。只输出 JSON 数组。
```

### Focus 追加指令（拼在 User 提示词后；本任务用「错别字+直辖市」）

错别字+直辖市（**本任务主力**）：
```
本批聚焦两类样本约各半：(1)错别字类category=typo：text中姓名或地址含形近/音近错别字，金标为正确字；(2)直辖市地址：province与city同为北京市/上海市/天津市/重庆市之一(直辖市省市同名)，区县为该市真实市辖区。其余字段与噪声要求不变。
```

可选补充（长生僻街道/港澳覆盖）：
```
本批侧重：乡级街道名含长生僻名(如吾斯塘博依街道/某某镇/乡)，或地址为港澳特别行政区(堂区/街道命名特殊)。street 与 detail_address 边界遵守 System 约定。
```

第二轮聚焦 C（**港澳台行政映射 + 地址截断token + 裸姓名 + 连续电话**，当前最大缺口）：
```
本批聚焦四类约各四分之一：(1)港澳台：province=香港特别行政区/澳门特别行政区/台湾省，city=香港岛/九龙/氹仔/台北市/高雄市等，district=中西区/花地玛堂区/信义区/左营区等真实堂区/区；(2)地址含生僻token：SOHO/写字楼/园区/巷/弄/里/英文大厦名/邮编，detail_address 须完整不截断；(3)裸姓名开头（无"收件人"标签，姓名直接在句首）；(4)电话为连续数字：大陆11位1开头、港8位、澳8位、台10位09开头，不带横杠/空格/+852/+853前缀。其余字段与噪声要求不变。
```
> 注：带横杠/空格/+852/+853 的电话格式属后续「口径增强」，本轮**不生成**（当前抽取式 raw 输出与 BIO 连续段对带分隔符电话支持不足）。

## 三、输出文件与路径（格式规范）

| 用途 | 路径 | 说明 |
| :--- | :--- | :--- |
| **训练增广（本任务输出）** | `data/llm_gen/train_focus_b.jsonl` | **新文件**。建议 200–400 条，typo 与直辖市约各半 |
| **第二轮聚焦训练（C 轮输出）** | `data/llm_gen/train_focus_c.jsonl` | **新文件**。200–400 条，港澳台/截断token/裸姓名/连续电话约各四分之一 |
| 已有部分聚焦样本 | `data/llm_gen/train_focus.jsonl` | 主会话已生成 104 条，**勿覆盖**，可一并合并 |
| 基础训练集 | `data/llm_gen/train_street.jsonl` | 351 条（7 字段含街道），合并时用 |
| **评测集（不变）** | `data/llm_gen/test_street.jsonl` | 149 条，**只读，勿改勿增** |

**格式（务必）：**
- **JSONL，每行一个 JSON 对象，UTF-8**（若模型输出 JSON 数组，需转成每行一条）。
- 每行字段：`text, category, recipient_name, phone, province, city, district, street, detail_address`。
  （`id / split / source_model` 可选，生成器会自动补。）
- 金标恒**规范简体**；缺失字段空串；电话 11 位以 1 开头。
- **街道边界**：`street`=乡级行政单位（望京街道/镇/乡）；`detail_address`=街道**以下**路名门牌；无街道则 street 空、detail 含完整地址。
- **直辖市**：province 与 city 同值（北京市/上海市/天津市/重庆市）。
- **typo**：text 含错别字，金标为**正确字**。
- **不重叠**：train_focus_b 的 text 不得与 test_street 重复。

## 四、生成命令（任选其一）

用仓库生成器（推荐，自动补 id/split、去重、断点写盘）：
```bash
cd D:\SourceCode\BioChain-Net
set PYTHONUTF8=1
.venv\Scripts\python -m src.data_gen.llm_data_generator ^
  --model qwen3.8-flash --count 300 --batch-size 5 --split train ^
  --out data/llm_gen/train_focus_b.jsonl --timeout 90 --retries 2 ^
  --config data/api_config.json ^
  --focus "本批聚焦两类样本约各半：(1)错别字类category=typo：text中姓名或地址含形近/音近错别字，金标为正确字；(2)直辖市地址：province与city同为北京市/上海市/天津市/重庆市之一(直辖市省市同名)，区县为该市真实市辖区。其余字段与噪声要求不变。"
```
（Git Bash 把 `^` 换 `\`、`set` 换 `export`。）

或自行调 API（端点/密钥读 `data/api_config.json`），用第二节提示词，输出按第三节格式写盘。

## 五、质量验收（生成后自检）

- 行数 ≥ 目标；JSONL 每行可解析；9 字段齐全。
- typo 占比 ≈ 一半且金标为正确字；直辖市占比 ≈ 一半且 province==city。
- 街道边界正确（street 非空时 detail 不含该街道名）。
- 与 test_street 文本零重叠。
- 金标对齐率抽查：用 `src.core.tagging_head.align_span_positions(text, gold_span)` 应能定位（>90%）。

## 六、生成后交接（回主会话或自行执行）

```bash
# 合并增广训练集（另存，不覆盖）
.venv\Scripts\python -c "import json;rows=[json.loads(l) for p in ['data/llm_gen/train_street.jsonl','data/llm_gen/train_focus.jsonl','data/llm_gen/train_focus_b.jsonl','data/llm_gen/train_focus_c.jsonl'] for l in open(p,encoding='utf-8') if l.strip()];open('data/llm_gen/train_aug.jsonl','w',encoding='utf-8').writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)"
# 重训 + 在不变 test_street 上对比基线 w6(85.7/51.7)
.venv\Scripts\python -m src.pipeline.train_neural --train data/llm_gen/train_aug.jsonl --test data/llm_gen/test_street.jsonl --epochs 6 --backend cpu --seed 42 --ckpt checkpoints/biochain_aug.pt --out data/eval_10k/results_aug.json
```
重点看 **typo 类整句（原 0%）** 与 **直辖市省（原 54%）** 是否回升；整体字段/整句对比 85.7%/51.7%。
若提升：更新仪表盘 `results.json`（`eval_messy --ckpt biochain_aug.pt --data test_street --out data/eval_10k/results.json`）并提交。