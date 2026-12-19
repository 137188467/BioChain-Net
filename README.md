# BioChain-Net · 字符级端到端纯神经结构化提取网络（V4.1）

> 一种基于**分块 Delta 记忆（Chunkwise Delta Memory）+ 快慢双权重可塑性 + 字符级端到端自回归**的轻量神经网络架构。
> **中文快递收件人信息结构化提取**为当前核心验证与落地场景，支持中国大陆（31 省 / 350+ 地市州盟）及港澳台多形态地址。

**核心立意（不可妥协，见 [`CONSTRAINTS.md`](CONSTRAINTS.md)）：端到端纯神经。** 原始文本（含简体、繁体、全角、脱敏 `*`、emoji、4 字节生僻字、英文/葡文地址）**直接进网络**，7 字段 JSON **100% 由神经网络自回归生成**。`src/model/` 与 `src/pipeline/infer.py` 中**零正则、零关键词规则、零词典查表、零输入输出改写**。

---

## 一、当前版本状态（V4.1 · 2026-12-19）

**当前生产主权重**：`checkpoints/sft_v4_small.pt`（对应 `sft_v4_small_20261219_0709_v4_1_realworld.pt`，FP32/BF16 约 `148.6 MB`；C++ INT8 导出权重 `deploy/cpp/exported/v4_small_int8_weights.pt` 约 **`37.1 MB`**）。

### 1. V4-4096 字符级架构亮点
- **1 个汉字 = 1 个 Token**：词表 `V = 4,096`（`configs/v4_char_vocab.json`），包含 16 基础控制符 + 8 JSON 字段控制符（`<F_NAME>`…`<F_DETAIL>`）+ 256 Byte-Fallback 零 OOV 兜底 + 96 ASCII + 160 全角标点数字 + **3,304 高频简繁核心汉字** + **256 `<RESERVED>` 热插预留槽**。
- **彻底根除 UTF-8 半字节乱码**：高频中文单步整字输出；极生僻字/4 字节 Ext-B~E 汉字自动走 256 Byte-Fallback 无损回退，后续扩充生僻字可热插预留槽，无需全量重训。
- **CPU 推理提速与体积压缩**：相较 V3 字节级，中文解码步数减少 ~2.7×；本机实测 C++ LibTorch 单线程 INT8（`--threads 1`）约 **280–450 ms/条**（具体耗时取决于宿主机 CPU 型号），导出权重仅 `37.1 MB`，适合 1–2 核 CPU 服务器独立部署。

### 2. 核心评测成绩（V4.1 实测）

| 评测集 | 样本数 | JSON 合法率 | 7 字段准确率 | 整句精确率 | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **冻结盲测 (`blind_test_1200`)** | 1,200 | **100.00%** | **100.00%** | **100.00%** (1,200/1,200) | 全部 17 个噪声/繁简/脱敏/复杂电话桶全满分 |
| **全枚举地理探针 (`geo_probe_549`)** | 549 | **100.00%** | **99.84%** | **99.27%** | 省 / 市 / 区县 / 电话全部 **100.00%** |
| **本地大陆真实压力集（31 省 354 市）** | 2,233 | **99.51%** | **98.13%** | **91.18%**（核心 6 字段 **93.37%**） | 非仓库自带测试集；姓名 **100.00%**（0 错）、电话 **99.96%**（仅 1 错）、省 **99.60%** |
| **自动化合规与架构测试 (`pytest`)** | 22 项 | — | — | **22 / 22 通过** | 含零规则、零热路径同步与 V4 词表/编解码单测 |

> 完整设计、历史演进（V1→V2→V3→V4）与训练配方详见 [`docs/V4_CHAR_LEVEL_ARCH_PLAN_2026-12-18.md`](docs/V4_CHAR_LEVEL_ARCH_PLAN_2026-12-18.md) 与 [`biochain_net.md`](biochain_net.md)。

---

## 二、Windows PowerShell 使用说明

以下所有命令均在 **Windows PowerShell 5.1+** 下实测通过（注意：PowerShell 5.1 不支持 `&&`，多条命令请用 `;` 分隔）。

### 1. 环境初始化（首次）

```powershell
Set-Location D:\SourceCode\BioChain-Net
$env:PYTHONUTF8 = "1"

# 创建虚拟环境并安装依赖
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install opencc-python-reimplemented
```

### 2. Python 单条推理（命令行快速验证）

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m src.pipeline.infer `
  --config configs\model_v4_small.yaml `
  --checkpoint checkpoints\sft_v4_small.pt `
  --text "请帮忙寄到以下地址：区志强 0755-86612345 广东省深圳市南山区粤海街道科技园南区W1栋502"
```

### 3. 冻结盲测全量评估与单元测试

```powershell
# 运行 1,200 条冻结盲测
.\.venv\Scripts\python.exe -m src.pipeline.evaluate `
  --config configs\model_v4_small.yaml `
  --checkpoint checkpoints\sft_v4_small.pt `
  --blind-test data\recipient_v2_preserve_fixed\blind_test.jsonl `
  --out data\v4_eval_check.json

# 运行全部合规与单元测试
.\.venv\Scripts\python.exe -m pytest tests\ -v
```

### 4. 启动本地可视化仪表盘（Node.js，固定端口 3000）

```powershell
npm install          # 首次安装 express / tsx
npm run dev          # 启动服务，浏览器打开 http://localhost:3000
```

### 5. PowerShell 调用 HTTP 接口（避免中文乱码的标准写法）

Windows PowerShell 5.1 的 `Invoke-RestMethod` 直接传中文字符串可能因默认编码导致服务端收到乱码，**请务必显式转成 UTF-8 字节数组**：

```powershell
# 1) 健康检查
Invoke-RestMethod -Uri "http://127.0.0.1:3000/api/health" -Method Get

# 2) 单条地址结构化识别（推荐标准 UTF-8 写法）
$payload = @{
    text  = "收货人：林清玄，电话：１５０１２１１１１９９，地址：湖北省荆门市掇刀区瓶窑镇芙蓉中路８４４号2座1607室"
    task  = "recipient_extraction"
    think = $false
} | ConvertTo-Json -Compress

$utf8Bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
$res = Invoke-RestMethod `
    -Uri "http://127.0.0.1:3000/api/v2/infer" `
    -Method Post `
    -ContentType "application/json; charset=utf-8" `
    -Body $utf8Bytes

# 格式化打印完整返回
$res | ConvertTo-Json -Depth 5
```

---

## 三、C++ 独立推理服务编译与运行说明

C++ 服务端位于 `deploy/cpp/`，基于 **LibTorch + cpp-httplib + nlohmann/json**，零 Python 运行时依赖，适合生产环境 CPU 部署。

### 1. 导出 V4.1 INT8 权重（从 `.pt` 导出约 37.1 MB）

```powershell
.\.venv\Scripts\python.exe deploy\cpp\export_weights.py `
  --config configs\model_v4_small.yaml `
  --checkpoint checkpoints\sft_v4_small.pt `
  --out-dir deploy\cpp\exported `
  --dtype int8
```

导出完成后会在 `deploy\cpp\exported\` 生成：
- `v4_small_int8_weights.pt`（INT8 量化权重，37.1 MB）
- `v4_small_int8_config.json`（模型结构与 `arch_hash`）
- `v4_small_int8_vocab.json`（4,096 字符词表）
- `v4_small_int8_references.json`（一致性对齐参考用例）

### 2. 编译 C++ 可执行程序（Windows + VS2022 + CMake + LibTorch）

> 详细依赖安装见 [`deploy/cpp/README.md`](deploy/cpp/README.md)。本机已配置 `D:/libtorch` 时可直接编译：

```powershell
cmake -S deploy\cpp -B deploy\cpp\build -DCMAKE_PREFIX_PATH=D:/libtorch
cmake --build deploy\cpp\build --config Release
```

编译产物：`deploy\cpp\build\Release\biochain_server.exe`。

### 3. 运行 C++ 服务（PowerShell）

> **注意**：`biochain_server.exe` 需能加载 LibTorch DLL（`D:\libtorch\lib`），建议在启动前将 `D:\libtorch\lib` 加入当前会话 `PATH`；并显式传入 V4 的 `--config` 与 `--weights`。

```powershell
$env:PATH = "D:\libtorch\lib;$env:PATH"
Set-Location D:\SourceCode\BioChain-Net\deploy\cpp

# 方式 1：快速自检模式（不启动 HTTP，跑完内置用例即退出）
.\build\Release\biochain_server.exe `
  --config exported\v4_small_int8_config.json `
  --weights exported\v4_small_int8_weights.pt `
  --threads 1 `
  --test

# 方式 2：启动 HTTP 推理服务（生产常驻）
.\build\Release\biochain_server.exe `
  --config exported\v4_small_int8_config.json `
  --weights exported\v4_small_int8_weights.pt `
  --host 0.0.0.0 `
  --port 3000 `
  --threads 1
```

### 4. C++ 启动参数说明

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--config` | `exported/v3_small_int8_config.json` | **V4 务必显式指定** `exported/v4_small_int8_config.json` |
| `--weights` | `exported/v3_small_int8_weights.pt` | **V4 务必显式指定** `exported/v4_small_int8_weights.pt` |
| `--host` | `0.0.0.0` | 监听地址 |
| `--port` | `3000` | 监听端口（与仪表盘冲突时可改如 `8080`） |
| `--threads` | `1` | LibTorch CPU 线程数；1–2 核服务器强烈建议设为 `1`（避免线程争抢），多核可设为 `2`~`4` |
| `--test` | 关闭 | 仅执行启动预热 + 1 条内置测试样本并退出，用于部署冒烟验证 |

---

## 四、服务端 HTTP 接口与返回字段说明

C++ 推理服务（`biochain_server.exe`）与 Node.js 仪表盘服务（`server.ts`）对外提供一致的核心推理接口。

### 1. 健康检查：`GET /api/health`

C++ 服务端返回示例：
```json
{
  "status": "ok",
  "backend": "libtorch_cpu_int8",
  "tier": "v4_small",
  "arch_hash": "bd77bc232d33690cdde4a362298215cd7d4784acdd314091ab89ec3832ee7ec4",
  "torch_threads": 1
}
```
> 注：Node.js 仪表盘服务端（`server.ts`）的 `GET /api/health` 返回 `{ "backend": ..., "v2_workbench": true }`。

### 2. 结构化推理：`POST /api/v2/infer`

#### 请求体（`Content-Type: application/json; charset=utf-8`）

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- | :--- |
| `text` | `string` | 是 | — | 原始收件人文本（无需任何清洗或正则预处理，直接原样传入） |
| `task` | `string` | 否 | `"recipient_extraction"` | 任务名称，收件人地址提取固定为 `"recipient_extraction"` |
| `think` | `boolean` | 否 | `false` | 预留的慢思考开关；**当前 V4.1 仅训练了快直出模式，请保持 `false`** |
| `max_new_bytes` | `integer` | 否 | `512` | **仅 C++ 服务端支持**：最大解码步数上限（防极端异常输入死循环） |

#### 响应体示例

```json
{
  "source": "v2_pure_neural_cpp",
  "tier": "v4_small",
  "fields": {
    "recipient_name": "区志强",
    "phone": "0755-86612345",
    "province": "广东省",
    "city": "深圳市",
    "district": "南山区",
    "street": "粤海街道",
    "detail_address": "科技园南区W1栋502"
  },
  "raw_json": "{\"recipient_name\":\"区志强\",\"phone\":\"0755-86612345\",\"province\":\"广东省\",\"city\":\"深圳市\",\"district\":\"南山区\",\"street\":\"粤海街道\",\"detail_address\":\"科技园南区W1栋502\"}",
  "json_valid": true,
  "think_trace": "",
  "thinking_mode": "fast_direct",
  "confidence": 0.9999,
  "arch_hash": "bd77bc232d33690cdde4a362298215cd7d4784acdd314091ab89ec3832ee7ec4",
  "latency_ms": 312.4
}
```

#### 顶层返回字段说明

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `source` | `string` | 推理引擎来源（C++ 为 `"v2_pure_neural_cpp"`，Node.js 仪表盘为 `"v2_pure_neural_live"`） |
| `tier` | `string` | 当前模型档位（如 `"v4_small"`） |
| `fields` | `object` | 结构化提取后的 7 个规范字段（见下表） |
| `raw_json` | `string` | 模型解码器输出的原始 JSON 字符串（用于排查异常或留痕审计） |
| `json_valid` | `boolean` | 输出是否为合法 JSON 且包含全部 7 个规范字段；**为 `false` 时不可直接入库** |
| `think_trace` | `string` | 慢思考轨迹文本（`think=false` 时为空字符串 `""`） |
| `thinking_mode` | `string` | 实际执行模式：`"fast_direct"`（快直出）或 `"slow_think"`（慢思考） |
| `confidence` | `number` | 模型解码序列置信度（`0.0 ~ 1.0`，由生成 token 概率几何平均得出） |
| `arch_hash` | `string` | 模型架构哈希（用于校验线上权重与预期版本一致） |
| `latency_ms` | `number` | 本次单条推理耗时（毫秒） |

#### `fields` 7 字段规范口径

| 字段 | 含义 | 口径说明 |
| :--- | :--- | :--- |
| `recipient_name` | 收件人姓名/称呼 | 保留原字（简繁保真），不含口语前缀/后缀；如原文为称呼（`陈先生`/`林小姐`）则如实提取 |
| `phone` | 联系电话 | 半角输出；手机号去 `+86`/空格/短横线；隐私脱敏保留 `*`（如 `138****5678`）；座机保留区号与分机连字符（如 `0755-86612345-802`） |
| `province` | 省 / 直辖市 / 自治区 / 特别行政区 | 规范全称（如 `广东省`、`北京市`、`内蒙古自治区`、`香港特别行政区`）；原文缺省时由网络根据地理知识反推补全 |
| `city` | 地级市 / 自治州 / 地区 / 盟 | 规范全称；4 直辖市填同省名（如 `北京市`）；香港填 `香港岛`/`九龙`/`新界`；澳门填 `澳门半岛`/`氹仔`/`路环` |
| `district` | 区 / 县 / 县级市 / 旗 | 规范全称（如 `南山区`、`昆山市`、`伊金霍洛旗`）；不设区地级市或无区信息时可为空 `""` |
| `street` | 街道 / 镇 / 乡 / 苏木 | 原文明确出现乡级行政单位时提取，**未写则为空 `""`** |
| `detail_address` | 详细地址 | 街道以下的路名、门牌号、小区/大厦、楼栋单元室号等 |

---

## 五、识别不准的时候，如何判断出来？（业务侧 4 层质检指南）

> **重要原则**：BioChain-Net 推理引擎本身严格保持**端到端零规则纯神经**；而在**业务调用方 / API 网关层**，强烈建议结合下面 **4 层信号** 联合判定“是否可信、是否需要人工复核”，**不要只看 `confidence` 一个值**（神经网络在残缺地址上可能出现“高置信误猜”）。

### 第 1 层：协议与完整性硬拦截（必检，命中即拦截）
- `json_valid !== true`（JSON 语法损坏或缺少 7 字段之一，例如个别不设区地级市出现字段滑移导致 `detail_address` 缺失）；
- 核心必填字段为空：`recipient_name == ""`、`phone == ""`、`province == ""` 或 `detail_address == ""`；
- `raw_json` 中出现乱码替换符 `\uFFFD`（``）。

### 第 2 层：置信度 `confidence` 分级预警（基于 V4.1 2,233 条本地真实集实测标定）

| 置信度区间 | 实测触发比例 | 区间内错误命中率 | 建议处理策略 |
| :--- | :---: | :---: | :--- |
| **`confidence < 0.98`** | ~1.0% (23/2,233) | **95.7%** (22/23) | **高风险拦截**：直接标记待人工复核 |
| **`0.98 <= confidence < 0.99`** | ~1.1% (24/2,233) | **75.0%** (18/24) | **中风险标黄**：进入异步抽检 / 界面高亮提示操作员确认（`< 0.99` 累计错误命中率为 85.1%） |
| **`confidence >= 0.99`** | ~97.9% | 极低 | **正常放行**，但仍需过下面第 3、4 层轻量业务校验 |

### 第 3 层：原文一致性校验（专抓“高置信漏抄/重复循环/滑移”）
在调用方用几行轻量逻辑对照原始 `text` 核验：
1. **电话核验**：大陆手机号既无 `-` 也无 `*` 时长度应为 11 位；若出现非标准位数（如 10 位或 12 位）或数字串在原文（转半角去分隔符后）里找不到，立即标红。
2. **字段滑移核验**：若 `detail_address == ""` 且 `street` 长度 > 15 字（或 `street` 里包含 `号`/`栋`/`楼`/`室`），说明详细地址滑入了 `street` 字段，立即拦截。
3. **重复循环核验**：若任一字段出现连续重复 3 次以上的相同子串（自回归偶发复读），立即拦截。

### 第 4 层：业务侧行政区划树核验（专抓“无省无市残缺地址高置信猜错”）
- 将模型返回的 `(province, city, district)` 与业务侧标准行政区划表（可参考本仓库 `data/admin/`）做一次哈希查表：
  - 若 `province` 不在合法 34 省级集合中，或 `(province, city)` / `(city, district)` 不存在父子归属关系（例如残缺地址把 `梅江区` 猜成 `梅江市`），立即拦截并提示人工补全。
- **持续进化闭环**：把线上拦截到的真实难例脱敏登记到 `data/eval_edge_cases/user_hard_cases.jsonl`，定期通过 `src/data/augment_v4_1_realworld.py` 这类定向数据增强脚本在 Colab A100 上做 1–2 Epoch 续训（约 3–6 分钟），即可零规则彻底根治。

---

## 六、项目目录与核心资产

```text
BioChain-Net/
├── configs/
│   ├── model_v4_small.yaml              # V4-4096 生产模型配置
│   ├── v4_char_vocab.json               # 4,096 冻结字符词表（含 256 预留槽）
│   └── hardware.yaml                    # 硬件后端探测优先级（npu→rocm→cuda→cpu）
├── src/
│   ├── model/
│   │   ├── biochain_v4.py               # V4 字符级核心模型（Chunkwise Delta Memory）
│   │   ├── char_tokenizer.py            # 字符 + 256 Byte-Fallback 零 OOV 分词器
│   │   └── delta_memory.py              # 数值稳定的分块 Delta 记忆模块
│   ├── pipeline/
│   │   ├── pretrain.py                  # M2 预训练入口
│   │   ├── train_sft.py                 # SFT 微调/续训入口
│   │   ├── evaluate.py                  # 冻结盲测与分桶评测入口
│   │   └── infer.py                     # 零规则端到端纯神经推理入口
│   └── data/
│       ├── build_v4_vocab.py            # V4 词表构建脚本
│       ├── build_v4_sft_dataset.py      # V4 基础 SFT 数据集构建
│       ├── clean_and_aug_v4_name_copy.py# 开放词表姓名拷贝增强
│       └── augment_v4_1_realworld.py    # V4.1 真实场景 7 类定向增强
├── deploy/cpp/
│   ├── src/main.cpp                     # C++ LibTorch HTTP 推理服务
│   ├── export_weights.py                # FP32 / INT8 / INT4 权重导出脚本
│   └── exported/                        # 导出产物（v4_small_int8_weights.pt 等）
├── notebooks/colab_train.ipynb          # Google Colab A100 一键续训与评测 Notebook
├── server.ts                            # Node.js / Express 本地仪表盘服务（端口 3000）
├── public/dashboard.html                # 本地可视化工作台前端
├── data/
│   ├── recipient_v4/train.jsonl.gz      # V4.1 现役训练集（143,572 条，16.17 MB）
│   ├── recipient_v2_preserve_fixed/blind_test.jsonl  # 1,200 条冻结盲测集
│   └── eval_geo_probe/geo_probe.jsonl   # 549 条全枚举地理探针
├── docs/V4_CHAR_LEVEL_ARCH_PLAN_2026-12-18.md  # V4 架构方案与里程碑实测记录
├── CONSTRAINTS.md                       # 不可妥协的工程红线与六道门禁
└── biochain_net.md                      # 研发设计总文档
```
