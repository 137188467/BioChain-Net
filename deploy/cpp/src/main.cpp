#include <httplib.h>
#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <string>

#include "biochain_model.hpp"

using json = nlohmann::json;

namespace {

struct ServerArgs {
    std::string config_path = "exported/v3_small_int8_config.json";
    std::string weights_path = "exported/v3_small_int8_weights.pt";
    std::string host = "0.0.0.0";
    int port = 3000;
    int num_threads = 1; // Optimal for 1-2 physical core CPU servers
    bool test_only = false;
};

ServerArgs parse_args(int argc, char** argv) {
    ServerArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--config" && i + 1 < argc) {
            args.config_path = argv[++i];
        } else if (key == "--weights" && i + 1 < argc) {
            args.weights_path = argv[++i];
        } else if (key == "--host" && i + 1 < argc) {
            args.host = argv[++i];
        } else if (key == "--port" && i + 1 < argc) {
            args.port = std::stoi(argv[++i]);
        } else if (key == "--threads" && i + 1 < argc) {
            args.num_threads = std::stoi(argv[++i]);
        } else if (key == "--test") {
            args.test_only = true;
        }
    }
    return args;
}

void set_cors_headers(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
}

} // namespace

int main(int argc, char** argv) {
    ServerArgs args = parse_args(argc, argv);

    if (args.num_threads > 0) {
        torch::set_num_threads(args.num_threads);
    }
    torch::set_num_interop_threads(1);

    std::cout << "[BioChain-Net C++] Loading config: " << args.config_path << std::endl;
    std::cout << "[BioChain-Net C++] Loading weights: " << args.weights_path << std::endl;

    biochain::BioChainV2Model model;
    try {
        model.load(args.config_path, args.weights_path);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Model load failed: " << e.what() << std::endl;
        return 1;
    }

    std::string precision_label = model.using_int4
        ? "int4_avx2_woq"
        : (model.using_int8 ? "int8_avx2_woq" : model.config.export_dtype);
    std::cout << "[BioChain-Net C++] Model loaded (tier=" << model.config.tier
              << ", precision=" << precision_label
              << ", arch_hash=" << model.config.arch_hash.substr(0, 12)
              << ", torch_threads=" << torch::get_num_threads() << ")" << std::endl;

    // Warm up CPU kernels once at startup
    try {
        auto t0 = std::chrono::steady_clock::now();
        auto warm = model.infer_single("收件人：测试，13800138000，北京市朝阳区", "recipient_extraction", false, 32);
        auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[BioChain-Net C++] Warm-up completed in " << ms << " ms" << std::endl;

        if (args.test_only) {
            auto t1 = std::chrono::steady_clock::now();
            auto res1 = model.infer_single("收件人：张三，13800138000，北京市朝阳区建国路88号SOHO现代城A座1201", "recipient_extraction", false, 256);
            auto ms1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            std::cout << "[TEST 1] (" << ms1 << " ms) valid=" << res1.json_valid << " raw=" << res1.raw_json << std::endl;
            return 0;
        }
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Warm-up/test failed: " << e.what() << std::endl;
        return 1;
    }

    httplib::Server svr;
    std::mutex infer_mutex;

    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        set_cors_headers(res);
        res.status = 204;
    });

    svr.Get("/api/health", [&](const httplib::Request&, httplib::Response& res) {
        set_cors_headers(res);
        json payload = {
            {"status", "ok"},
            {"backend", model.using_int4 ? "libtorch_cpu_int4" : (model.using_int8 ? "libtorch_cpu_int8" : "libtorch_cpu")},
            {"tier", model.config.tier},
            {"arch_hash", model.config.arch_hash},
            {"torch_threads", torch::get_num_threads()}
        };
        res.set_content(payload.dump(), "application/json; charset=utf-8");
    });

    svr.Post("/api/v2/infer", [&](const httplib::Request& req, httplib::Response& res) {
        set_cors_headers(res);
        try {
            json body = json::parse(req.body);
            std::string text = body.value("text", "");
            std::string task = body.value("task", "recipient_extraction");
            bool think = body.value("think", false);
            int64_t max_new_bytes = body.value("max_new_bytes", int64_t(512));

            if (text.empty()) {
                res.status = 400;
                res.set_content(json({{"error", "Missing or empty 'text' field"}}).dump(), "application/json; charset=utf-8");
                return;
            }

            biochain::InferResult out;
            double latency_ms = 0.0;
            {
                std::lock_guard<std::mutex> lock(infer_mutex);
                auto t0 = std::chrono::steady_clock::now();
                out = model.infer_single(text, task, think, max_new_bytes);
                latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }

            json response = {
                {"source", "v2_pure_neural_cpp"},
                {"tier", model.config.tier},
                {"fields", out.fields},
                {"raw_json", out.raw_json},
                {"json_valid", out.json_valid},
                {"think_trace", out.think_trace},
                {"thinking_mode", out.thinking_mode},
                {"confidence", out.confidence},
                {"arch_hash", out.arch_hash},
                {"latency_ms", std::round(latency_ms * 10.0) / 10.0}
            };
            res.set_content(response.dump(-1, ' ', false, json::error_handler_t::replace), "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json; charset=utf-8");
        }
    });

    std::cout << "[BioChain-Net C++] Listening on http://" << args.host << ":" << args.port << std::endl;
    if (!svr.listen(args.host, args.port)) {
        std::cerr << "[ERROR] Failed to bind " << args.host << ":" << args.port << std::endl;
        return 1;
    }
    return 0;
}
