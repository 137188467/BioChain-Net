# BioChain-Net V4.0 C++ LibTorch Web API（Windows Server 2022 纯 CPU 部署）

本目录提供一套完整的 **Python 权重导出 + C++ LibTorch 推理 + `cpp-httplib` Web API** 方案，用于在纯 CPU 的 Windows Server 2022 上脱离 Node.js 和 Python 运行时独立部署（同时向后兼容 V2 / V3 字节级权重与 **V4 字符级权重**）。

## 目录结构

- `export_weights.py`：加载模型权重并执行 `prepare_for_inference()`（折叠 Plastic LoRA 旁路），导出 LibTorch 可读的 TorchScript 权重档案（`*_weights.pt`）、模型配置（`*_config.json`）、V4 词表（`*_vocab.json`）和 Python 参考对齐样本（`*_references.json`）。
- `CMakeLists.txt`：CMake 构建脚本（自动拉取 `cpp-httplib` 与 `nlohmann/json`，链接 LibTorch）。
- `src/char_tokenizer.hpp`：V4.0 字符级编解码与 256 字节 Byte-Fallback / 8 字段控制符解析（4,096 词表）。
- `src/byte_tokenizer.hpp`：V2/V3 UTF-8 字节编码与控制符解析（264 词表）。
- `src/biochain_model.hpp`：完整 V2/V3/V4 增量缓存推理与 AVX2 Weight-Only INT8 GEMV 的 C++ LibTorch 实现。
- `src/main.cpp`：HTTP Web API 服务（提供 `GET /api/health` 与 `POST /api/v2/infer`，带 UTF-8 序列化容错）。

---

## 第一步：在开发机导出权重（推荐 V4-Small INT8，仅 37.1 MB）

```powershell
.venv\Scripts\python.exe deploy\cpp\export_weights.py `
  --config configs/model_v4_small.yaml `
  --checkpoint checkpoints/sft_v4_small.pt `
  --out-dir deploy\cpp\exported `
  --dtype int8
```

导出后会在 `deploy\cpp\exported\` 生成：
- `v4_small_int8_weights.pt`（37.1 MB）
- `v4_small_int8_config.json`
- `v4_small_int8_vocab.json`
- `v4_small_int8_references.json`

---

## 第二步：在 Windows 编译 C++ 服务端

### 前置依赖
1. **Visual Studio 2022**（安装“使用 C++ 的桌面开发”工作负载，含 MSVC 与 CMake）。
2. **LibTorch CPU Release 版**：
   从 PyTorch 官网下载 Windows CPU Release 压缩包（例如 `libtorch-win-shared-with-deps-latest.zip`），解压到 `C:\libtorch`。

### 编译命令（在 `x64 Native Tools Command Prompt for VS 2022` 中执行）

```powershell
cd deploy\cpp
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_PREFIX_PATH="C:/libtorch"
cmake --build build --config Release
```

编译完成后，可执行文件与 LibTorch `.dll` 会自动输出到 `deploy\cpp\build\Release\`。

---

## 第三步：在 Windows Server 2022 运行与测试

将 `build\Release\` 目录和 `exported\` 目录拷贝到服务器同一目录下，启动服务：

```powershell
.\biochain_server.exe `
  --config exported\v4_small_int8_config.json `
  --weights exported\v4_small_int8_weights.pt `
  --host 0.0.0.0 `
  --port 3000 `
  --threads 1
```

### 接口测试

1. **健康检查**：
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:3000/api/health" -Method Get
```

2. **结构化地址提取推理**：
```powershell
$body = @{ text = "收件人：张三，13800138000，北京市朝阳区建国路88号SOHO现代城A座1201" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:3000/api/v2/infer" -Method Post -Body $body -ContentType "application/json; charset=utf-8"
```
可用返回结果与 `exported\v2_base_references.json` 中的 Python 输出逐字段核对。

### 注册为 Windows 后台服务（可选）
推荐使用 [NSSM](https://nssm.cc/) 将 `biochain_server.exe` 注册为 Windows 服务，实现开机自启与崩溃自动拉起。
