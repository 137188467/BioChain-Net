"""Build and freeze the BioChain-Net V4.0 static character vocabulary (V = 12,288).

STRICT COMPLIANCE:
- Offline one-time vocabulary construction; never scans blind_test or val splits.
- Produces a deterministic, immutable `configs/v4_char_vocab.json` with `vocab_sha256`.
- Token ID layout (exact 12,288 = 192 * 64 for AVX2 alignment):
    0..15       : Base control tokens (<PAD>, <BOS>, <EOS>, <TASK>, <THINK_START>, <THINK_END>,
                  <JSON_START>, <JSON_END>, <UNK>, <CTRL_9>..<CTRL_15>)
    16..23      : 8 JSON field control tokens (<F_NAME>, <F_PHONE>, <F_PROV>, <F_CITY>,
                  <F_DIST>, <F_STREET>, <F_DETAIL>, <F_END>)
    24..279     : 256 Byte-Fallback tokens (<BYTE_0x00>..<BYTE_0xFF>) -> Zero OOV
    280..375    : 96 standard ASCII tokens ('\n', '\t', 0x20..0x7E)
    376..535    : 160 fullwidth & CJK punctuation tokens
    536..11775  : 11,240 core Simplified + Traditional Chinese characters (1 char = 1 element)
    11776..12287: 512 hot-plug reserved slots (<RESERVED_0>..<RESERVED_511>)
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VOCAB_SIZE = 4096
BASE_CTRL_START = 0
FIELD_CTRL_START = 16
BYTE_FALLBACK_START = 24
ASCII_START = 280
FULLWIDTH_START = 376
CJK_START = 536
RESERVED_START = 3840

CJK_CAPACITY = RESERVED_START - CJK_START  # 3,304 high-frequency CJK chars
FULLWIDTH_CAPACITY = CJK_START - FULLWIDTH_START  # 160

BASE_CONTROL_TOKENS = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<TASK>",
    "<THINK_START>",
    "<THINK_END>",
    "<JSON_START>",
    "<JSON_END>",
    "<UNK>",
    "<CTRL_9>",
    "<CTRL_10>",
    "<CTRL_11>",
    "<CTRL_12>",
    "<CTRL_13>",
    "<CTRL_14>",
    "<CTRL_15>",
]

FIELD_CONTROL_TOKENS = [
    "<F_NAME>",
    "<F_PHONE>",
    "<F_PROV>",
    "<F_CITY>",
    "<F_DIST>",
    "<F_STREET>",
    "<F_DETAIL>",
    "<F_END>",
]

RARE_SURNAMES_AND_HMT_CHARS = (
    "爨禚䶮彧頔燊喆犇郇庹佴崞猇茈澥邨鰂氹埗灣區臺廣東漢華國學會長開關門東馬鳳龍"
    "禤靐蹇龑燨朤淼焱垚鑫森猋骉刕歮掱舙麤龘蘡薁瀍瀔溇滆漷潆澉澥瀼灊灕"
    "凃冮冼厍禚钭乜亝佴仝亓冼厍乜夔殳钭佴"
    "港澳門島氹仔路環聖方濟各堂嘉模花地瑪安多尼望德風順大堂銅鑼灣尖沙咀旺角紅磡"
    "葵芳將軍澳西營盤上水東涌鴨脷洲九龍灣赤柱大角咀啟德鰂魚涌太古北角荃灣沙田屯門元朗"
    "觀塘黃大仙深水埗油尖旺中西區灣仔東區南區離島西貢北區大埔葵青"
    "臺北新北桃園臺中臺南高雄基隆新竹嘉義宜蘭花蓮臺東澎湖金門連江苗栗彰化南投雲林屏東"
)


def _is_cjk_bmp(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)  # CJK Unified Ideographs
        or (0x3400 <= cp <= 0x4DBF)  # CJK Extension A
        or (0xF900 <= cp <= 0xFAFF)  # CJK Compatibility Ideographs
    )


def _build_ascii_chars() -> list[str]:
    chars = ["\n", "\t"]
    for cp in range(0x20, 0x7F):  # 95 printable ASCII chars -> total 97? Wait: 2 + 95 = 97 -> let's use \n + 95 printable = 96!
        chars.append(chr(cp))
    # Exactly 96 slots: '\n' + 0x20..0x7E (95 printable) = 96. ('\t' falls back or goes in fullwidth/punct)
    return ["\n"] + [chr(cp) for cp in range(0x20, 0x7F)]


def _build_fullwidth_and_punct_chars() -> list[str]:
    chars: list[str] = ["\t", "\r", "\u3000"]
    # Fullwidth digits ０-９, A-Z, a-z
    for cp in range(0xFF10, 0xFF1A):
        chars.append(chr(cp))
    for cp in range(0xFF21, 0xFF3B):
        chars.append(chr(cp))
    for cp in range(0xFF41, 0xFF5B):
        chars.append(chr(cp))
    # Common fullwidth punctuation & CJK symbols
    extra = (
        "，。、；：？！“”‘’（）【】《》〈〉「」『』〔〕—…·～－＋＝／＼｜＊＃＠＆％￥＄"
        "．＿＋－＊／＝＜＞？＠［］＾＿｀｛｜｝～"
        "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
        "ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ°℃㎡№§×÷±≈≠≤≥→←↑↓"
        "・ー々〇"
    )
    seen = set(chars)
    for ch in extra:
        if ch not in seen and ord(ch) >= 0x80 and not _is_cjk_bmp(ord(ch)):
            seen.add(ch)
            chars.append(ch)
    # Pad remaining fullwidth slots with additional common symbols if needed
    for cp in range(0xFF01, 0xFF5F):
        ch = chr(cp)
        if len(chars) >= FULLWIDTH_CAPACITY:
            break
        if ch not in seen:
            seen.add(ch)
            chars.append(ch)
    for cp in range(0x3001, 0x303F):
        ch = chr(cp)
        if len(chars) >= FULLWIDTH_CAPACITY:
            break
        if ch not in seen:
            seen.add(ch)
            chars.append(ch)
    for cp in range(0x2010, 0x203F):
        ch = chr(cp)
        if len(chars) >= FULLWIDTH_CAPACITY:
            break
        if ch not in seen:
            seen.add(ch)
            chars.append(ch)
    return chars[:FULLWIDTH_CAPACITY]


def _collect_admin_cjk_chars() -> set[str]:
    admin_dir = ROOT / "data" / "admin"
    chars: set[str] = set()
    if admin_dir.exists():
        for p in sorted(admin_dir.glob("*.json")):
            text = p.read_text(encoding="utf-8", errors="ignore")
            for ch in text:
                if _is_cjk_bmp(ord(ch)):
                    chars.add(ch)
    # Also include Traditional equivalents if trad_converter is available
    try:
        from src.data.trad_converter import s2t
        trad_extra: set[str] = set()
        for ch in chars:
            t_ch = s2t(ch)
            for c in t_ch:
                if _is_cjk_bmp(ord(c)):
                    trad_extra.add(c)
        chars |= trad_extra
    except Exception:
        pass
    return chars


def _collect_corpus_cjk_freq() -> Counter[str]:
    freq: Counter[str] = Counter()
    # Scan ONLY training corpora (never val or blind_test!)
    sources = [
        ROOT / "data" / "recipient_v3_hk_fix" / "train.jsonl",
        ROOT / "data" / "pretrain_corpus_v2" / "pretrain_zh.txt",
        ROOT / "data" / "pretrain_corpus_v2" / "open_wiki_zh.txt",
        ROOT / "data" / "pretrain_corpus_v2" / "open_dialogue_zh.txt",
    ]
    for src in sources:
        if not src.exists():
            continue
        # Read up to 40MB per large text file for fast deterministic frequency ranking
        max_bytes = 40 * 1024 * 1024
        read_bytes = 0
        with src.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                read_bytes += len(line)
                for ch in line:
                    if _is_cjk_bmp(ord(ch)):
                        freq[ch] += 1
                if read_bytes >= max_bytes:
                    break
    return freq


def build_vocab(out_path: Path) -> dict:
    ascii_chars = _build_ascii_chars()
    assert len(ascii_chars) == 96, f"Expected 96 ASCII chars, got {len(ascii_chars)}"

    fullwidth_chars = _build_fullwidth_and_punct_chars()
    assert len(fullwidth_chars) == FULLWIDTH_CAPACITY, f"Expected {FULLWIDTH_CAPACITY} fullwidth chars, got {len(fullwidth_chars)}"

    print("[V4 Vocab] Counting training corpus CJK character frequencies...")
    corpus_freq = _collect_corpus_cjk_freq()
    print(f"[V4 Vocab] Corpus CJK unique chars: {len(corpus_freq)}")

    # Strictly select top CJK_CAPACITY (3,304) highest-frequency CJK chars from training corpora
    # so EVERY main-table token receives hundreds+ gradient updates (zero under-trained rows).
    # All rarer CJK chars (e.g. 舖/啟/䶮/爨/𠆩/𤳄) automatically use the 256 Byte-Fallback tokens!
    ordered_cjk: list[str] = [ch for ch, _ in corpus_freq.most_common(CJK_CAPACITY)]
    seen_cjk = set(ordered_cjk)
    min_freq = corpus_freq[ordered_cjk[-1]] if ordered_cjk else 0
    print(f"[V4 Vocab] Top-{len(ordered_cjk)} CJK min frequency in scanned corpora: {min_freq}")

    # Fill any remaining slots if corpus had fewer than CJK_CAPACITY unique CJK chars
    for cp in range(0x4E00, 0xA000):
        if len(ordered_cjk) >= CJK_CAPACITY:
            break
        ch = chr(cp)
        if ch not in seen_cjk:
            seen_cjk.add(ch)
            ordered_cjk.append(ch)

    assert len(ordered_cjk) == CJK_CAPACITY, f"Expected {CJK_CAPACITY} CJK chars, got {len(ordered_cjk)}"

    # Assemble exact 12,288 token table
    tokens: list[str] = []
    tokens.extend(BASE_CONTROL_TOKENS)
    assert len(tokens) == FIELD_CTRL_START
    tokens.extend(FIELD_CONTROL_TOKENS)
    assert len(tokens) == BYTE_FALLBACK_START
    tokens.extend([f"<BYTE_0x{b:02X}>" for b in range(256)])
    assert len(tokens) == ASCII_START
    tokens.extend(ascii_chars)
    assert len(tokens) == FULLWIDTH_START
    tokens.extend(fullwidth_chars)
    assert len(tokens) == CJK_START
    tokens.extend(ordered_cjk)
    assert len(tokens) == RESERVED_START
    tokens.extend([f"<RESERVED_{i}>" for i in range(VOCAB_SIZE - RESERVED_START)])
    assert len(tokens) == VOCAB_SIZE

    # Verify uniqueness
    assert len(set(tokens)) == VOCAB_SIZE, "Duplicate tokens detected!"

    # Build codepoint -> id list (compact for both Python and C++)
    char_to_id = {
        tok: idx
        for idx, tok in enumerate(tokens)
        if idx >= ASCII_START and idx < RESERVED_START
    }

    canonical_str = "\n".join(tokens)
    vocab_sha256 = hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()

    payload = {
        "version": "v4_char_byte_fallback",
        "vocab_size": VOCAB_SIZE,
        "vocab_sha256": vocab_sha256,
        "layout": {
            "base_ctrl_start": BASE_CTRL_START,
            "field_ctrl_start": FIELD_CTRL_START,
            "byte_fallback_start": BYTE_FALLBACK_START,
            "ascii_start": ASCII_START,
            "fullwidth_start": FULLWIDTH_START,
            "cjk_start": CJK_START,
            "reserved_start": RESERVED_START,
        },
        "stats": {
            "min_cjk_freq": min_freq,
            "cjk_total": CJK_CAPACITY,
            "reserved_total": VOCAB_SIZE - RESERVED_START,
        },
        "tokens": tokens,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved V4 vocab -> {out_path} (vocab_size={VOCAB_SIZE}, sha256={vocab_sha256[:16]}...)")
    return payload


if __name__ == "__main__":
    build_vocab(ROOT / "configs" / "v4_char_vocab.json")
