"""Offline Simplified/Traditional Chinese converter & bidirectional orthography quality gates.

STRICT COMPLIANCE:
- OFFLINE DATA GENERATION ONLY. Never import this module in `src/model/` or `src/pipeline/infer.py`.
- Uses OpenCC (`s2t`, `s2hk`, `s2tw`, `t2s`) to eliminate the legacy 54-char partial translation bug.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Mapping

from opencc import OpenCC


@lru_cache(maxsize=8)
def _get_cc(config: str) -> OpenCC:
    return OpenCC(config)


def to_traditional(text: str, variant: str = "s2t") -> str:
    """Convert simplified Chinese text to full traditional Chinese (`s2t` / `s2hk` / `s2tw`)."""
    if not text:
        return text
    cfg = variant if variant in ("s2t", "s2hk", "s2tw") else "s2t"
    return _get_cc(cfg).convert(text)


def to_simplified(text: str) -> str:
    """Convert traditional Chinese text to simplified Chinese (`t2s`)."""
    if not text:
        return text
    return _get_cc("t2s").convert(text)


# High-frequency characters that are unambiguously simplified when appearing in pure-traditional Chinese addresses
_COMMON_SIMP_ONLY = set(
    "区省市县镇乡街路号栋楼层室单元座院弄巷广场大厦园岛环湾门关东广辽陕苏浙鲁豫鄂湘川贵云琼"
    "宁蒙藏华国电邮详详细发收件联话机址运递万观桥馆宝兴际业凤丽阳历芦龟莺盐卫兰龙凤庆汉"
    "沈阳济青岛厦郑长重庆贵昆拉萨乌鲁木齐银兰西宁呼和浩特哈尔滨"
    "陈张刘赵黄吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"
)
# Keep only characters that actually change under s2t
_STRICT_SIMP_CHARS = frozenset(ch for ch in _COMMON_SIMP_ONLY if to_traditional(ch, "s2t") != ch)
_STRICT_TRAD_CHARS = frozenset(to_traditional(ch, "s2t") for ch in _STRICT_SIMP_CHARS)


def find_unconverted_simplified(text: str) -> list[str]:
    """Return simplified-only characters remaining in a text expected to be pure traditional."""
    return [ch for ch in text if ch in _STRICT_SIMP_CHARS]


def find_unexpected_traditional(text: str) -> list[str]:
    """Return traditional-only characters appearing in a text expected to be pure simplified."""
    return [ch for ch in text if ch in _STRICT_TRAD_CHARS]


def check_orthography_gate(
    raw_text: str,
    target: Mapping[str, str],
    expected_script: str = "auto",
) -> list[str]:
    """Bidirectional orthography quality gate for offline dataset validation.

    Args:
        expected_script: "simplified" | "traditional" | "mixed" | "auto"
    Returns:
        List of violation messages (empty if clean).
    """
    violations: list[str] = []
    joined_target = "".join(str(v) for v in target.values())
    raw_has_simp = bool(find_unconverted_simplified(raw_text))
    raw_has_trad = bool(find_unexpected_traditional(raw_text))

    mode = expected_script
    if mode == "auto":
        if raw_has_simp and not raw_has_trad:
            mode = "simplified"
        elif raw_has_trad and not raw_has_simp:
            mode = "traditional"
        else:
            mode = "mixed"

    if mode == "simplified":
        bad_trad = find_unexpected_traditional(joined_target)
        if bad_trad:
            violations.append(f"Pure-simplified input produced traditional chars in target: {''.join(sorted(set(bad_trad)))}")
    elif mode == "traditional":
        bad_simp = find_unconverted_simplified(joined_target)
        if bad_simp:
            violations.append(f"Pure-traditional input left unconverted simplified chars in target: {''.join(sorted(set(bad_simp)))}")
    return violations
