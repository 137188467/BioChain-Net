#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace biochain {

constexpr int64_t VOCAB_SIZE = 264;
constexpr int64_t PAD_ID = 256;
constexpr int64_t BOS_ID = 257;
constexpr int64_t EOS_ID = 258;
constexpr int64_t TASK_ID = 259;
constexpr int64_t THINK_START_ID = 260;
constexpr int64_t THINK_END_ID = 261;
constexpr int64_t JSON_START_ID = 262;
constexpr int64_t JSON_END_ID = 263;

class ByteTokenizer {
public:
    static std::vector<int64_t> encode_raw(const std::string& text) {
        std::vector<int64_t> ids;
        ids.reserve(text.size());
        for (unsigned char b : text) {
            ids.push_back(static_cast<int64_t>(b));
        }
        return ids;
    }

    static std::vector<int64_t> build_prompt_ids(
        const std::string& raw_text,
        const std::string& task_name = "recipient_extraction",
        bool enable_think = false) {
        std::vector<int64_t> ids;
        ids.reserve(4 + task_name.size() + raw_text.size());
        ids.push_back(BOS_ID);
        ids.push_back(TASK_ID);
        for (unsigned char b : task_name) {
            ids.push_back(static_cast<int64_t>(b));
        }
        ids.push_back(static_cast<int64_t>('\n'));
        for (unsigned char b : raw_text) {
            ids.push_back(static_cast<int64_t>(b));
        }
        ids.push_back(enable_think ? THINK_START_ID : JSON_START_ID);
        return ids;
    }

    static std::pair<std::string, std::string> extract_json_payload(const std::vector<int64_t>& token_ids) {
        std::string think_str;
        std::string json_str;
        bool in_think = false;
        bool in_json = false;

        for (int64_t tid : token_ids) {
            if (tid == THINK_START_ID) {
                in_think = true;
                continue;
            }
            if (tid == THINK_END_ID) {
                in_think = false;
                continue;
            }
            if (tid == JSON_START_ID) {
                in_json = true;
                continue;
            }
            if (tid == JSON_END_ID || tid == EOS_ID) {
                if (in_json) {
                    break;
                }
                continue;
            }
            if (tid >= 0 && tid <= 255) {
                char c = static_cast<char>(static_cast<unsigned char>(tid));
                if (in_think) {
                    think_str.push_back(c);
                } else if (in_json) {
                    json_str.push_back(c);
                }
            }
        }
        return {think_str, json_str};
    }
};

} // namespace biochain
