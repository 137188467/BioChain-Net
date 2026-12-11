"""Offline Stage-1 self-supervised denoising corruptor (STRICTLY OFFLINE — never used in inference).

Generates paired (noisy_raw_text -> canonical_simplified_text) training pairs covering:
1. Traditional / fullwidth / typo / punctuation drop / decorative symbol injection
2. Corrupted phones: mistyped separators, irregular spaces, emoji, virtual prefixes
   (170/171/165/167), 700 privacy numbers, 950/400/800, landlines, and extension numbers
   canonicalized as `<main>-<ext>`
3. Contrastive masking pairs: decorative stars (stripped) vs. privacy masks `*`/`＊`
   (strictly preserved as half-width `*` with zero hallucination)
"""

from __future__ import annotations

import random

_SIMP_TO_TRAD = str.maketrans(
    "广东省深圳市南山区海口龙华国贸大道电话号码收件人联系转分机地址街道张陈刘"
    "发发货欧阳明月黄志强香港特别行政区弥敦道号座楼单元室",
    "廣東省深圳市南山區海口龍華國貿大道電話號碼收件人聯繫轉分機地址街道張陳劉"
    "發發貨歐陽明月黃志強香港特別行政區彌敦道號座樓單元室",
)
_HALF_TO_FULL = str.maketrans(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-+. ",
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ－＋．　",
)
_TYPO_SWAPS: list[tuple[str, str]] = [
    ("海南省", "海楠省"),
    ("龙华区", "隆华区"),
    ("大道", "大到"),
    ("广东省", "广栋省"),
    ("街道", "街到"),
    ("科技园", "科技圆"),
]
_SEPARATORS = ["-", "—", "_", "/", ".", "·", "|", " ", "  ", "--", "✨", "★"]
_EXT_CONNECTORS = ["转", "分机", "分机号", "-", "#", " 转 ", " 分机 ", "EXT", ","]
_DECORATORS = ["★", "✨", "☎️", "📱", "🙏", "【", "】"]


def corrupt_phone_to_noisy(canonical_phone: str, rng: random.Random) -> str:
    """Apply realistic separator/space/fullwidth/prefix noise while keeping target canonical."""
    if "-" in canonical_phone:
        parts = canonical_phone.split("-")
        main = parts[0]
        ext = parts[-1]
        sep = rng.choice(_SEPARATORS[:10])
        conn = rng.choice(_EXT_CONNECTORS)
        if len(main) >= 11:
            noisy_main = f"{main[:3]}{sep}{main[3:7]}{sep}{main[7:]}"
        else:
            noisy_main = main
        noisy = f"{noisy_main}{conn}{ext}"
    else:
        sep1 = rng.choice(_SEPARATORS)
        sep2 = rng.choice(_SEPARATORS)
        if len(canonical_phone) == 11:
            noisy = f"{canonical_phone[:3]}{sep1}{canonical_phone[3:7]}{sep2}{canonical_phone[7:]}"
        else:
            noisy = canonical_phone
        if rng.random() < 0.35:
            prefix = rng.choice(["+86 ", "+86-", "+86", "86-"])
            noisy = prefix + noisy

    if rng.random() < 0.32:
        noisy = noisy.translate(_HALF_TO_FULL)
    if rng.random() < 0.25:
        deco = rng.choice(["☎️", "📱", "★"])
        noisy = f"{deco}{noisy}"
    return noisy


def generate_synthetic_phone_and_mask_pairs(rng: random.Random, count: int = 100) -> list[tuple[str, str]]:
    """Generate Stage-1 contrastive pairs for corrupted phones, 700/extensions, and mask fidelity."""
    pairs: list[tuple[str, str]] = []
    for _ in range(count):
        mode = rng.choice(["mobile_noisy", "v700_ext", "virtual_ext", "landline_ext", "masked_phone", "masked_name_addr"])
        if mode == "mobile_noisy":
            canonical = "1" + rng.choice(["38", "39", "50", "86", "99"]) + "".join(str(rng.randint(0, 9)) for _ in range(8))
            noisy = corrupt_phone_to_noisy(canonical, rng)
            pairs.append((f"电话：{noisy}", f"电话：{canonical}"))
        elif mode == "v700_ext":
            main = "700" + "".join(str(rng.randint(0, 9)) for _ in range(8))
            ext = "".join(str(rng.randint(0, 9)) for _ in range(4))
            canonical = f"{main}-{ext}"
            noisy = corrupt_phone_to_noisy(canonical, rng)
            pairs.append((f"隐私号：{noisy}", f"隐私号：{canonical}"))
        elif mode == "virtual_ext":
            main = rng.choice(["170", "171", "165", "167", "9501"]) + "".join(str(rng.randint(0, 9)) for _ in range(7 if rng.random() < 0.5 else 8))
            ext = "".join(str(rng.randint(0, 9)) for _ in range(4))
            canonical = f"{main}-{ext}"
            noisy = corrupt_phone_to_noisy(canonical, rng)
            pairs.append((f"联系：{noisy}", f"联系：{canonical}"))
        elif mode == "landline_ext":
            area = rng.choice(["010", "021", "0755", "0571"])
            host = "".join(str(rng.randint(0, 9)) for _ in range(8))
            ext = "".join(str(rng.randint(0, 9)) for _ in range(3))
            canonical = f"{area}-{host}-{ext}"
            noisy = f"{area} {host} 转 {ext}"
            pairs.append((f"固话：{noisy}", f"固话：{canonical}"))
        elif mode == "masked_phone":
            head = rng.choice(["138", "139", "186", "700"])
            tail = "".join(str(rng.randint(0, 9)) for _ in range(4))
            ext = "".join(str(rng.randint(0, 9)) for _ in range(4))
            if rng.random() < 0.5:
                canonical = f"{head}****{tail}-{ext}"
                noisy = f"★電話：{head}-＊＊＊＊ {tail}轉{ext}".translate(_HALF_TO_FULL if rng.random() < 0.5 else str.maketrans("", ""))
            else:
                canonical = f"{head}****{tail}"
                noisy = f"電話：{head} ＊＊＊＊ {tail}"
            pairs.append((noisy, f"电话：{canonical}"))
        else:
            surname = rng.choice(["张", "李", "陈", "刘", "欧阳"])
            stars = rng.choice(["*", "**"])
            canonical = f"收件人：{surname}{stars}，高新南一道****室"
            noisy = f"★收件人：{surname.translate(_SIMP_TO_TRAD)}{'＊' * len(stars)}，高新南一道＊＊＊＊室🙏"
            pairs.append((noisy, canonical))
    return pairs


def corrupt_chinese_text(clean_text: str, rng: random.Random) -> str:
    """Produce a realistic noisy variant of clean Simplified Chinese text for denoising pretraining."""
    out = clean_text
    if rng.random() < 0.35:
        out = out.translate(_SIMP_TO_TRAD)
    if rng.random() < 0.25:
        for right, wrong in _TYPO_SWAPS:
            if right in out and rng.random() < 0.5:
                out = out.replace(right, wrong, 1)
    if rng.random() < 0.25:
        out = out.translate(_HALF_TO_FULL)
    if rng.random() < 0.25:
        out = rng.choice(_DECORATORS) + out + rng.choice(_DECORATORS)
    return out
