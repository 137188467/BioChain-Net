#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace biochain {

constexpr int64_t V4_VOCAB_SIZE = 4096;
constexpr int64_t V4_PAD_ID = 0;
constexpr int64_t V4_BOS_ID = 1;
constexpr int64_t V4_EOS_ID = 2;
constexpr int64_t V4_TASK_ID = 3;
constexpr int64_t V4_THINK_START_ID = 4;
constexpr int64_t V4_THINK_END_ID = 5;
constexpr int64_t V4_JSON_START_ID = 6;
constexpr int64_t V4_JSON_END_ID = 7;
constexpr int64_t V4_UNK_ID = 8;

constexpr int64_t V4_F_NAME_ID = 16;
constexpr int64_t V4_F_PHONE_ID = 17;
constexpr int64_t V4_F_PROV_ID = 18;
constexpr int64_t V4_F_CITY_ID = 19;
constexpr int64_t V4_F_DIST_ID = 20;
constexpr int64_t V4_F_STREET_ID = 21;
constexpr int64_t V4_F_DETAIL_ID = 22;
constexpr int64_t V4_F_END_ID = 23;

constexpr int64_t V4_BYTE_FALLBACK_START = 24;
constexpr int64_t V4_BYTE_FALLBACK_END = 279;
constexpr int64_t V4_ASCII_START = 280;
constexpr int64_t V4_RESERVED_START = 3840;

namespace utf8_util {

inline std::string sanitize_utf8_replace(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    const size_t n = raw.size();
    size_t i = 0;
    while (i < n) {
        unsigned char b0 = static_cast<unsigned char>(raw[i]);
        if (b0 < 0x80) {
            out.push_back(static_cast<char>(b0));
            i += 1;
        } else if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n) {
            unsigned char b1 = static_cast<unsigned char>(raw[i + 1]);
            if (b1 >= 0x80 && b1 <= 0xBF) {
                out.push_back(static_cast<char>(b0));
                out.push_back(static_cast<char>(b1));
                i += 2;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            i += 1;
        } else if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < n) {
            unsigned char b1 = static_cast<unsigned char>(raw[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(raw[i + 2]);
            unsigned char lo1 = (b0 == 0xE0) ? 0xA0 : 0x80;
            unsigned char hi1 = (b0 == 0xED) ? 0x9F : 0xBF;
            if (b1 >= lo1 && b1 <= hi1 && b2 >= 0x80 && b2 <= 0xBF) {
                out.push_back(static_cast<char>(b0));
                out.push_back(static_cast<char>(b1));
                out.push_back(static_cast<char>(b2));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            i += 1;
        } else if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < n) {
            unsigned char b1 = static_cast<unsigned char>(raw[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(raw[i + 2]);
            unsigned char b3 = static_cast<unsigned char>(raw[i + 3]);
            unsigned char lo1 = (b0 == 0xF0) ? 0x90 : 0x80;
            unsigned char hi1 = (b0 == 0xF4) ? 0x8F : 0xBF;
            if (b1 >= lo1 && b1 <= hi1 && b2 >= 0x80 && b2 <= 0xBF && b3 >= 0x80 && b3 <= 0xBF) {
                out.push_back(static_cast<char>(b0));
                out.push_back(static_cast<char>(b1));
                out.push_back(static_cast<char>(b2));
                out.push_back(static_cast<char>(b3));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            i += 1;
        } else {
            out.append("\xEF\xBF\xBD");
            i += 1;
        }
    }
    return out;
}

inline bool next_codepoint(const std::string& s, size_t& i, uint32_t& cp, size_t& byte_len) {
    const size_t n = s.size();
    if (i >= n) return false;
    unsigned char b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80) {
        cp = b0;
        byte_len = 1;
        i += 1;
        return true;
    }
    if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b1 & 0xC0) == 0x80) {
            cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F);
            byte_len = 2;
            i += 2;
            return true;
        }
    }
    if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < n) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
            byte_len = 3;
            i += 3;
            return true;
        }
    }
    if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < n) {
        unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
        unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
            byte_len = 4;
            i += 4;
            return true;
        }
    }
    cp = 0xFFFFFFFFu;
    byte_len = 1;
    i += 1;
    return true;
}

} // namespace utf8_util

class CharTokenizer {
public:
    std::vector<std::string> id_to_token;
    std::unordered_map<uint32_t, int64_t> cp_to_id;
    int64_t first_inactive_reserved = V4_RESERVED_START;

    void load(const std::string& vocab_path) {
        std::ifstream ifs(vocab_path);
        if (!ifs.is_open()) {
            throw std::runtime_error("Failed to open V4 vocab file: " + vocab_path);
        }
        nlohmann::json j;
        ifs >> j;
        id_to_token = j.at("tokens").get<std::vector<std::string>>();
        if (static_cast<int64_t>(id_to_token.size()) != V4_VOCAB_SIZE) {
            throw std::runtime_error("Unexpected V4 vocab size");
        }
        cp_to_id.clear();
        first_inactive_reserved = V4_VOCAB_SIZE;
        for (int64_t idx = V4_ASCII_START; idx < V4_VOCAB_SIZE; ++idx) {
            const std::string& tok = id_to_token[idx];
            if (idx >= V4_RESERVED_START && tok.rfind("<RESERVED_", 0) == 0) {
                if (first_inactive_reserved == V4_VOCAB_SIZE) {
                    first_inactive_reserved = idx;
                }
                continue;
            }
            size_t pos = 0, blen = 0;
            uint32_t cp = 0;
            if (utf8_util::next_codepoint(tok, pos, cp, blen) && pos == tok.size() && cp != 0xFFFFFFFFu) {
                cp_to_id[cp] = idx;
            }
        }
    }

    std::vector<int64_t> encode_raw(const std::string& text) const {
        std::vector<int64_t> ids;
        ids.reserve(text.size());
        size_t i = 0;
        while (i < text.size()) {
            size_t start = i, blen = 0;
            uint32_t cp = 0;
            utf8_util::next_codepoint(text, i, cp, blen);
            auto it = cp_to_id.find(cp);
            if (cp != 0xFFFFFFFFu && it != cp_to_id.end()) {
                ids.push_back(it->second);
            } else {
                for (size_t k = 0; k < blen; ++k) {
                    unsigned char b = static_cast<unsigned char>(text[start + k]);
                    ids.push_back(V4_BYTE_FALLBACK_START + static_cast<int64_t>(b));
                }
            }
        }
        return ids;
    }

    std::vector<int64_t> build_prompt_ids(
        const std::string& raw_text,
        const std::string& task_name = "recipient_extraction",
        bool enable_think = false) const {
        std::vector<int64_t> ids;
        ids.push_back(V4_BOS_ID);
        ids.push_back(V4_TASK_ID);
        auto t_ids = encode_raw(task_name + "\n");
        ids.insert(ids.end(), t_ids.begin(), t_ids.end());
        auto r_ids = encode_raw(raw_text);
        ids.insert(ids.end(), r_ids.begin(), r_ids.end());
        ids.push_back(enable_think ? V4_THINK_START_ID : V4_JSON_START_ID);
        return ids;
    }

    std::string decode_tokens(const std::vector<int64_t>& token_ids) const {
        std::string out;
        std::string raw_bytes;
        auto flush = [&]() {
            if (!raw_bytes.empty()) {
                out.append(utf8_util::sanitize_utf8_replace(raw_bytes));
                raw_bytes.clear();
            }
        };
        for (int64_t tid : token_ids) {
            if (tid >= V4_BYTE_FALLBACK_START && tid <= V4_BYTE_FALLBACK_END) {
                raw_bytes.push_back(static_cast<char>(static_cast<unsigned char>(tid - V4_BYTE_FALLBACK_START)));
            } else if (tid >= V4_ASCII_START && tid < V4_VOCAB_SIZE) {
                flush();
                const std::string& tok = id_to_token[tid];
                if (tok.rfind("<RESERVED_", 0) != 0) {
                    out.append(tok);
                }
            }
        }
        flush();
        return out;
    }

    std::pair<std::string, std::string> extract_json_payload(const std::vector<int64_t>& token_ids) const {
        std::vector<int64_t> think_ids;
        std::vector<int64_t> raw_json_ids;
        std::unordered_map<std::string, std::vector<int64_t>> field_buckets;
        std::string cur_field;
        bool saw_field_ctrl = false;
        bool in_think = false;
        bool in_json = false;

        auto field_name = [](int64_t tid) -> const char* {
            switch (tid) {
                case V4_F_NAME_ID: return "recipient_name";
                case V4_F_PHONE_ID: return "phone";
                case V4_F_PROV_ID: return "province";
                case V4_F_CITY_ID: return "city";
                case V4_F_DIST_ID: return "district";
                case V4_F_STREET_ID: return "street";
                case V4_F_DETAIL_ID: return "detail_address";
                default: return nullptr;
            }
        };

        for (int64_t tid : token_ids) {
            if (tid == V4_THINK_START_ID) { in_think = true; continue; }
            if (tid == V4_THINK_END_ID) { in_think = false; continue; }
            if (tid == V4_JSON_START_ID) { in_json = true; continue; }
            if (tid == V4_F_END_ID || tid == V4_JSON_END_ID || tid == V4_EOS_ID) {
                if (in_json) break;
                continue;
            }
            if (in_think) {
                if (tid >= V4_BYTE_FALLBACK_START) think_ids.push_back(tid);
            } else if (in_json) {
                if (const char* fname = field_name(tid)) {
                    saw_field_ctrl = true;
                    cur_field = fname;
                    field_buckets[cur_field] = {};
                } else if (tid >= V4_BYTE_FALLBACK_START) {
                    if (saw_field_ctrl && !cur_field.empty()) {
                        field_buckets[cur_field].push_back(tid);
                    } else {
                        raw_json_ids.push_back(tid);
                    }
                }
            }
        }

        std::string think_text = decode_tokens(think_ids);
        std::string json_text;
        if (saw_field_ctrl) {
            nlohmann::json obj = nlohmann::json::object();
            for (const auto& kv : field_buckets) {
                obj[kv.first] = decode_tokens(kv.second);
            }
            json_text = obj.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        } else {
            json_text = decode_tokens(raw_json_ids);
        }
        return {think_text, json_text};
    }
};

} // namespace biochain
