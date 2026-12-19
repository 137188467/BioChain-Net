# BioChain-Net V3.0 C++ 服务端 `invalid UTF-8 byte 0xB9` 根治计划

> 制定日期：2026-12-18  
> 关联提交：`49525e7`（规划 3.0）、`ffc126d`（v3）  
> 合规基线：严格遵守 [`CONSTRAINTS.md`](../CONSTRAINTS.md) 零规则红线（严禁输入前正则替换脱敏号、严禁输出后规则清洗）。

---

## 一、故障现象与对照排查结论

### 1.1 报错信息
请求 `POST /api/v2/infer` 返回 HTTP 500：
```json
{
  "error": "[json.exception.type_error.316] invalid UTF-8 byte at index 40: 0xB9"
}
```

### 1.2 触发样本
```text
收件人：徐磊（示例）
手机：130****1010
地址：江苏省苏州市工业园区斜塘街道琉璃街25号海悦馨园
邮编：215123
```

### 1.3 已完成的对照实验
| 测试项 | 改动内容 | 结果 | 推论 |
| :--- | :--- | :---: | :--- |
| 测试 A | `工业园区` → `园区` | 仍报同一错误 | 排除 GBK `工`（`0xB9 0xA4`）及地址长度影响；错误发生在地址字段之前 |
| 测试 B | 去掉 `（示例）` 且 `****` 改为正常数字 | 正常 | 锁定触发点位于前两行非标准格式 |
| 测试 C | 保留 `（示例）`，仅将 `130****1010` 改为 `1301***1010`（同为 11 字节） | 正常 | 排除按字节长度截断；精准锁定触发因子为连续 4 个 `*`（`130****1010` 在 V3 `utf8_boundary_4b` 下 4 字节 ASCII patch 切分为 `130*`、`***1`、`010\n`，而 `1301***1010` 为 `1301`、`***1`、`010\n`） |

---

## 二、代码级根因定位

1. **解码期无 UTF-8 合法性约束**
   - `deploy/cpp/src/biochain_model.hpp` 中 `infer_single`（L842–L853）与 `infer_single_utf8`（L1085–L1096）对 264 个 token 做无约束 greedy `argmax`。
   - 原文 UTF-8 字节流中**完全不包含 `0xB9`**，因此第 40 字节的 `0xB9`（token ID 185，UTF-8 续字节）是神经网络自回归解码时新生成的非法孤立续字节。
2. **C++ 与 Python 字节解码行为不一致导致 500**
   - Python 端 `src/model/byte_tokenizer.py`（L128–L129）使用 `bytes(...).decode("utf-8", errors="replace")`，孤立字节会被替换为 ``（U+FFFD），不会引发序列化异常。
   - C++ 端 `deploy/cpp/src/byte_tokenizer.hpp`（L75–L84）直接裸 `push_back(c)`，未做 UTF-8 合法性解码；`biochain_model.hpp`（L1156–L1175）虽然捕获了 `json::parse` 异常（`json_valid = false`），但仍将含 `0xB9` 的脏字节存入 `out.raw_json`。
   - `deploy/cpp/src/main.cpp`（L157）默认以严格模式调用 `response.dump()`，校验 `raw_json` 失败直接抛出 `json.exception.type_error.316`，返回 HTTP 500。

---

## 三、待明确问题（实施改动前必须先调查清楚）

> **核心疑问**：神经网络在输入 `130****1010` 时**实际逐字节输出了什么**？第 40 字节处的孤立 `0xB9` 到底有没有语义含义，能否直接安全替换为 ``（U+FFFD）？

在动手改代码前，需优先完成以下 3 项调查：

### 3.1 调查神经网络原始输出字节流（Hex + Top-K Logits）
- **要查的内容**：打印该样本在推理时生成的完整 `generated_ids`（尤其是 `index 0..80` 的原始十六进制字节、ASCII/UTF-8 解码对照），以及**第 40 字节位置的 Top-5 候选 token 与概率/logit**。
- **判断 `0xB9` 的真实性质**：
  1. **落在 JSON 骨架/引号/键名处**：替换成 `` 后虽然不再 HTTP 500，但 `json_valid` 仍为 `false`，整条解析失败；
  2. **落在字段值内部（如 `recipient_name` 或 `phone`）**：替换成 `` 后 JSON 虽合法，但字段值会被静默污染成乱码 ``（违反脱敏保真与准确率要求）；
  3. **属于汉字残缺字节或量化漂移**：检查第 40 字节的前后字节，看 `0xB9` 是漏掉了 3 字节汉字首字节（如 `0xE5/0xE6/...`），还是原本应为合法 ASCII/汉字字节，但因 logits 极其接近被错误选为 `0xB9`。

### 3.2 对比 Python 原权重（FP32/BF16）与 C++ INT8 量化权重
- 用同一条 `130****1010` 样本分别跑：
  - Python 端 `checkpoints/sft_v3_small.pt`（非量化）；
  - C++ / 导出端 `v3_small_int8_weights.pt`（INT8 量化）。
- **判定方向**：
  - 若 **Python 正常、仅 C++ INT8 吐出 `0xB9`** → 根因偏 **INT8 量化精度漂移**，需重点检查量化误差 + 解码期 UTF-8 Mask 是否即可恢复完全正确输出；
  - 若 **Python 与 C++ 均吐出 `0xB9`** → 说明 V3 模型本身对 `130****1010`（4B ASCII patch `130*` + `***1`）存在 OOD 泛化盲区，除工程层防崩与解码约束外，还需补充脱敏号样本进入训练/回流闭环。

### 3.3 明确“直接转成 ``（U+FFFD）”的边界与风险
- **结论先行**：直接把孤立 `0xB9` 转成 ``（即 `errors="replace"`）**只能解决“接口不报 500 崩溃”**，**不能**默认等价于“语义安全”：
  - 如果 `0xB9` 是无意义噪声且不影响关键字段，或业务方允许通过 `json_valid == false` / `confidence < 0.995` 走复核兜底，则 `` 替换是安全的防崩底线；
  - 如果 `0xB9` 实际破坏了 `phone` / `recipient_name` / JSON 结构，则**不能**仅靠替换为 `` 结案，必须结合**解码期 UTF-8 状态机 Mask**（看屏蔽非法续字节后次优合法 token 是否能直接恢复正确输出）以及必要时的数据/量化修复来彻底解决。

---

## 四、拟定服务端根治方案（待第三节调查结论确认后执行）

### 第 1 层（源头阻断）：解码期纯 RFC 3629 UTF-8 状态机 Mask
- **修改文件**：`deploy/cpp/src/biochain_model.hpp`（`infer_single` 与 `infer_single_utf8` 两处解码循环；如 Python 端同现则同步评估）。
- **做法**：在 `argmax` 前维护轻量 UTF-8 状态机（`utf8_rem` 与合法续字节范围），将当前状态下违反 RFC 3629 的字节 token logit 置为 `-inf`：
  - `utf8_rem == 0`：屏蔽 `0x80–0xBF`（彻底禁止孤立 `0xB9`）、`0xC0–0xC1`、`0xF5–0xFF` 及 `PAD/BOS/TASK`；
  - `utf8_rem > 0`：仅允许合法 UTF-8 续字节区间（含 `0xE0/0xED/0xF0/0xF4` 首续字节边界）。
- **合规性**：与 `src/model/utf8_patcher.py` 同属纯 RFC 3629 字节协议层，零业务规则。

### 第 2 层（对齐 Python）：`ByteTokenizer::extract_json_payload` 增加 UTF-8 清洗
- **修改文件**：`deploy/cpp/src/byte_tokenizer.hpp`
- **做法**：实现与 Python `decode("utf-8", errors="replace")` 等价的 UTF-8 解码，防止命中 `max_new_bytes` 截断在多字节汉字中间时残留非法尾部字节。

### 第 3 层（防崩底线）：HTTP 序列化容错
- **修改文件**：`deploy/cpp/src/main.cpp`（L157）
- **做法**：将 `response.dump()` 改为：
  ```cpp
  response.dump(-1, ' ', false, json::error_handler_t::replace)
  ```
  确保任何极端情况下服务端都不会再抛出 `json.exception.type_error.316` 导致 HTTP 500。

### 第 4 步（回归门禁）
- 按 `CONSTRAINTS.md` 第五节要求，将该 `130****1010` + `（示例）` 样本登记入 `data/eval_edge_cases/user_hard_cases.jsonl` 作为永久回归探针。

---

## 五、环境前提备注

- 本机具备完整的 C++ 编译链（Visual Studio MSVC + CMake + LibTorch CPU Release，可按 `deploy/cpp/README.md` 直接本地重新编译 `biochain_server.exe`）；且项目已决策演进至 V4 字符级架构（详见 [`V4_CHAR_LEVEL_ARCH_PLAN_2026-12-18.md`](V4_CHAR_LEVEL_ARCH_PLAN_2026-12-18.md)）。
