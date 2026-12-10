"""输入文本归一化层：繁简归一、emoji/特殊符号清洗、全角转半角。

使不规范输入（繁体、繁简混排、emoji 表情、特殊符号、全角字符）在进入脉冲网络前
被还原为可识别的规范简体文本。金标按规范简体口径标注。
"""

from __future__ import annotations

import re
import unicodedata

try:
    from opencc import OpenCC
    _S2T = OpenCC("s2t")
    _T2S = OpenCC("t2s")
except Exception:  # opencc 未安装时退化为恒等（仅影响繁体类样本）
    _S2T = None
    _T2S = None


# 保留：CJK 统一表意文字（含扩展A）、ASCII 字母数字、常用中文标点与空白
_KEEP_PATTERN = re.compile(
    r"[^"
    r"\u4e00-\u9fff"
    r"\u3400-\u4dbf"
    r"0-9a-zA-Z"
    r"，,。.；;：:！!？?、（）()【】\[\]《》<>\"'“”‘’\-—_/\\|@#%&*+=·…\s"
    r"]"
)

_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U0001F000-\U0001F02F"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF"
    "\U00002B00-\U00002BFF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "\U000020E3"
    "]+",
    flags=re.UNICODE,
)


def to_simplified(text: str) -> str:
    if _T2S is not None:
        return _T2S.convert(text)
    return text


def to_traditional(text: str) -> str:
    if _S2T is not None:
        return _S2T.convert(text)
    return text


def fullwidth_to_halfwidth(text: str) -> str:
    chars = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:
            code = 32
        elif 0xFF01 <= code <= 0xFF5E:
            code -= 0xFEE0
        chars.append(chr(code))
    return "".join(chars)


def strip_emoji(text: str) -> str:
    return _EMOJI_PATTERN.sub("", text)


def strip_special(text: str) -> str:
    # 去除装饰性符号（★◆●○→≈等），保留语言字符与基本标点
    return _KEEP_PATTERN.sub("", text)


def normalize(text: str) -> str:
    """识别入口统一归一化：全角→半角、去 emoji/装饰符号、繁体→简体、压缩空白."""
    text = fullwidth_to_halfwidth(text)
    text = strip_emoji(text)
    text = strip_special(text)
    text = to_simplified(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return text.strip()


def has_traditional(text: str) -> bool:
    if _T2S is None:
        return False
    return _T2S.convert(text) != text