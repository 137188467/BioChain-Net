"""底层特征提取层 (Layer 1) —— 可学习特征版。

特征成员资格由 `LearnableLexicon` 的**可学习权重**决定（词表仅作先验种子），
而非硬编码 `字符 in 词表`。结构性特征（数字、标点、CJK 区间、行政区划参考数据）
按字符固有属性或权威参考数据计算。训练时由监督 span 与共现强化改写特征权重。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import re

from .admin_divisions import ADMIN
from .learnable_lexicon import LearnableLexicon
from .char_vocab import (
    CTX_ADDRESS,
    CTX_GENERAL,
    CTX_NAME,
    CTX_PHONE,
    FEATURE_NODES,
)


# 全国省级前缀与规范名（权威行政区划参考数据，含自治区/特别行政区/台湾省）
PROVINCE_PREFIXES: Tuple[str, ...] = tuple(ADMIN.province_prefixes)
PROVINCE_CANONICAL: Dict[str, str] = dict(ADMIN.province_canonical)
MUNICIPALITIES: Set[str] = {"北京市", "上海市", "天津市", "重庆市"}

# 结构性标点（Unicode 字符属性，非词表）
PUNCTUATION_CHARS: Set[str] = set("，,。.；;：:！!？?、/\\|（）()【】[] \t\n\r-—")


def is_cjk_ideograph(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2FA1F
    )


@dataclass
class CharFeatureProfile:
    """单个字符位置提取出的底层特征集合与局部角色偏置."""

    pos: int
    char: str
    feature_ids: List[int] = field(default_factory=list)
    context_channel: int = CTX_GENERAL
    recipient_role_bias: float = 0.0
    is_negated: bool = False
    is_filler: bool = False
    in_phone_span: bool = False


@dataclass
class SentenceAnalysis:
    """整句底层特征预分析结果，供阶段一预激活子图与短时快权重使用."""

    text: str
    profiles: List[CharFeatureProfile]
    phone_spans: List[Tuple[int, int, str]]
    clause_boundaries: List[int]
    has_negation_or_override: bool
    has_sender_interference: bool


class FeatureExtractor:
    """类脑底层并行特征提取器（特征权重可学习）."""

    PHONE_REGEX = re.compile(
        r"(?<!\d)(?:1[3-9]\d[\s\-]?\d{4}[\s\-]?\d{4}|0\d{2,3}[\s\-]?\d{7,8})(?!\d)"
    )

    def __init__(self, lexicon: Optional[LearnableLexicon] = None) -> None:
        self.dynamic_char_freq: Dict[str, int] = {}
        self.lexicon = lexicon if lexicon is not None else LearnableLexicon()
        self.pure_mode = False

    def observe_corpus_text(self, text: str) -> None:
        """在线统计字频（可学习统计量），辅助区分高频常字与低频生僻字."""
        for ch in text:
            if is_cjk_ideograph(ch):
                self.dynamic_char_freq[ch] = self.dynamic_char_freq.get(ch, 0) + 1

    def learn_from_supervision(self, text: str, annotations: Dict[str, str], lr: float = 0.3) -> None:
        """由标注 span 驱动特征权重学习（词表先验被经验改写）."""
        self.lexicon.learn_from_supervision(text, annotations, lr=lr)

    def is_rare_char(self, ch: str) -> bool:
        if not is_cjk_ideograph(ch):
            return False
        code = ord(ch)
        if code < 0x4E00 or code > 0x9FFF:  # CJK 扩展区，结构性生僻
            return True
        if self.lexicon.char_active(ch, "FEAT_RARE_CHAR"):  # 学习到的生僻关联
            return True
        return self.dynamic_char_freq.get(ch, 0) < 8  # 学习到的语料频率

    def estimate_high_stroke(self, ch: str) -> bool:
        if not is_cjk_ideograph(ch):
            return False
        if self.lexicon.char_active(ch, "FEAT_HIGH_STROKE"):
            return True
        code = ord(ch)
        if code > 0x9900 or code < 0x4E00:
            return True
        return self.is_rare_char(ch) and (code % 5 != 0)

    def analyze(self, text: str) -> SentenceAnalysis:
        n = len(text)
        profiles = [CharFeatureProfile(pos=i, char=text[i]) for i in range(n)]
        if self.pure_mode:
            # 纯神经前端：仅字符身份 + 结构性标点分句，无任何语义规则特征
            clause_starts = [0]
            for i, ch in enumerate(text):
                if ch in "，,。.；;！!？?\n" and i + 1 < n:
                    clause_starts.append(i + 1)
            return SentenceAnalysis(
                text=text, profiles=profiles, phone_spans=[],
                clause_boundaries=sorted(set(clause_starts + [n])),
                has_negation_or_override=False, has_sender_interference=False,
            )
        lex = self.lexicon

        # 1. 分句边界与标点（结构性）
        clause_starts = [0]
        for i, ch in enumerate(text):
            if ch in "，,。.；;！!？?\n":
                profiles[i].feature_ids.append(FEATURE_NODES["FEAT_PUNCT_SEP"])
                if i + 1 < n:
                    clause_starts.append(i + 1)
            elif ch in PUNCTUATION_CHARS:
                profiles[i].feature_ids.append(FEATURE_NODES["FEAT_PUNCT_SEP"])

        # 2. 连续电话区间（结构性数字模式）
        phone_spans: List[Tuple[int, int, str]] = []
        for m in self.PHONE_REGEX.finditer(text):
            s, e = m.start(), m.end()
            clean_digits = re.sub(r"\D", "", m.group(0))
            phone_spans.append((s, e, clean_digits))
            for pos in range(s, e):
                profiles[pos].in_phone_span = True
                profiles[pos].context_channel = CTX_PHONE
                profiles[pos].feature_ids.append(FEATURE_NODES["FEAT_PHONE_SPAN"])

        # 3. 角色/否定/改寄/垫词/关键词触发短语 —— 由可学习权重决定哪些短语激活
        sender_marks = self._find_phrase_spans(text, lex.active_phrases("FEAT_TRIG_SENDER"))
        recipient_marks = self._find_phrase_spans(text, lex.active_phrases("FEAT_TRIG_RECIPIENT"))
        override_marks = self._find_phrase_spans(text, lex.active_phrases("FEAT_TRIG_OVERRIDE"))
        negation_marks = self._find_phrase_spans(text, lex.active_phrases("FEAT_NEGATION"))
        filler_marks = self._find_phrase_spans(text, lex.active_phrases("FEAT_FILLER_WORD"))
        phone_kw_marks = self._find_phrase_spans(text, lex.active_phrases("FEAT_PHONE_KW"))
        addr_kw_marks = self._find_phrase_spans(text, lex.active_phrases("FEAT_ADDR_KW"))
        name_kw_marks = self._find_phrase_spans(text, lex.active_phrases("FEAT_NAME_KW"))

        for s, e in filler_marks:
            for pos in range(s, e):
                profiles[pos].is_filler = True
                profiles[pos].feature_ids.append(FEATURE_NODES["FEAT_FILLER_WORD"])
        for s, e in phone_kw_marks:
            for pos in range(s, e):
                profiles[pos].context_channel = CTX_PHONE
                profiles[pos].feature_ids.append(FEATURE_NODES["FEAT_PHONE_KW"])
        for s, e in addr_kw_marks:
            for pos in range(s, e):
                profiles[pos].context_channel = CTX_ADDRESS
                profiles[pos].feature_ids.append(FEATURE_NODES["FEAT_ADDR_KW"])
        for s, e in name_kw_marks:
            for pos in range(s, e):
                profiles[pos].context_channel = CTX_NAME
                profiles[pos].feature_ids.append(FEATURE_NODES["FEAT_NAME_KW"])

        clause_bounds = sorted(set(clause_starts + [n]))
        has_neg_or_override = bool(negation_marks or override_marks)
        has_sender = bool(sender_marks)
        last_override_pos = override_marks[-1][0] if override_marks else -1

        for c_idx in range(len(clause_bounds) - 1):
            cs, ce = clause_bounds[c_idx], clause_bounds[c_idx + 1]
            events: List[Tuple[int, int, str]] = []
            for s, e in sender_marks:
                if cs <= s < ce:
                    events.append((s, e, "SENDER"))
            for s, e in recipient_marks:
                if cs <= s < ce:
                    events.append((s, e, "RECIPIENT"))
            for s, e in negation_marks:
                if cs <= s < ce:
                    events.append((s, e, "NEGATION"))
            for s, e in override_marks:
                if cs <= s < ce:
                    events.append((s, e, "OVERRIDE"))
            events.sort(key=lambda x: x[0])

            for s, e, etype in events:
                feat_key = {
                    "SENDER": "FEAT_TRIG_SENDER",
                    "RECIPIENT": "FEAT_TRIG_RECIPIENT",
                    "NEGATION": "FEAT_NEGATION",
                    "OVERRIDE": "FEAT_TRIG_OVERRIDE",
                }[etype]
                for pos in range(s, e):
                    profiles[pos].feature_ids.append(FEATURE_NODES[feat_key])

            current_bias = 0.25 if last_override_pos == -1 else (-0.35 if ce <= last_override_pos else 0.45)
            current_negated = False
            ev_ptr = 0
            for pos in range(cs, ce):
                while ev_ptr < len(events) and events[ev_ptr][0] == pos:
                    _, _, etype = events[ev_ptr]
                    if etype == "SENDER":
                        current_bias = -1.10
                        current_negated = False
                    elif etype == "NEGATION":
                        current_bias = 0.95
                        current_negated = True
                    elif etype == "RECIPIENT":
                        if not current_negated:
                            current_bias = 0.95 if last_override_pos == -1 or pos >= last_override_pos else 0.10
                    elif etype == "OVERRIDE":
                        current_bias = 1.45
                        current_negated = False
                    ev_ptr += 1

                clause_str = text[cs:ce]
                if any(neg_kw in clause_str for neg_kw in ("不要", "别寄", "不用寄", "作废", "取消")) and (
                    last_override_pos == -1 or ce <= last_override_pos + 2
                ):
                    if not any(ov in clause_str for ov in ("改寄", "改发", "换成", "改成", "改为")):
                        current_negated = True
                        current_bias = max(current_bias, 0.95)

                profiles[pos].recipient_role_bias = current_bias
                profiles[pos].is_negated = current_negated

        # 4. 行政区划（参考数据）与详细地址标记（可学习短语）
        for prov in sorted(PROVINCE_PREFIXES, key=len, reverse=True):
            start = 0
            while True:
                idx = text.find(prov, start)
                if idx == -1:
                    break
                for pos in range(idx, idx + len(prov)):
                    profiles[pos].feature_ids.append(FEATURE_NODES["FEAT_PROV_SUFFIX"])
                    if profiles[pos].context_channel == CTX_GENERAL:
                        profiles[pos].context_channel = CTX_ADDRESS
                start = idx + len(prov)

        for marker in lex.active_phrases("FEAT_DETAIL_MARKER"):
            start = 0
            while True:
                idx = text.find(marker, start)
                if idx == -1:
                    break
                for pos in range(idx, idx + len(marker)):
                    profiles[pos].feature_ids.append(FEATURE_NODES["FEAT_DETAIL_MARKER"])
                    if profiles[pos].context_channel == CTX_GENERAL:
                        profiles[pos].context_channel = CTX_ADDRESS
                start = idx + len(marker)

        # 5. 逐字符特征：数字/标点结构性；姓氏/偏旁/生僻由可学习权重决定
        compound_surnames = lex.compound_surnames()
        i = 0
        while i < n:
            ch = text[i]
            prof = profiles[i]

            if ch.isdigit():
                prof.feature_ids.append(FEATURE_NODES["FEAT_DIGIT"])
                if prof.context_channel == CTX_GENERAL and prof.in_phone_span:
                    prof.context_channel = CTX_PHONE
            elif ch.isascii() and ch.isalnum():
                prof.feature_ids.append(FEATURE_NODES["FEAT_LATIN_ALNUM"])

            if ch in ("省", "区") and i > 0 and text[max(0, i - 3) : i + 1].endswith(("省", "自治区", "特别行政区")):
                prof.feature_ids.append(FEATURE_NODES["FEAT_PROV_SUFFIX"])
                prof.context_channel = CTX_ADDRESS
            if ch in ("市", "州", "盟"):
                prof.feature_ids.append(FEATURE_NODES["FEAT_CITY_SUFFIX"])
                prof.context_channel = CTX_ADDRESS
            if ch in ("区", "县", "旗"):
                prof.feature_ids.append(FEATURE_NODES["FEAT_DIST_SUFFIX"])
                prof.context_channel = CTX_ADDRESS

            # 复姓（可学习短语）优先，单姓（可学习字符权重）
            if i + 1 < n and text[i : i + 2] in compound_surnames:
                prof.feature_ids.append(FEATURE_NODES["FEAT_SURNAME"])
                profiles[i + 1].feature_ids.append(FEATURE_NODES["FEAT_SURNAME"])
                if prof.context_channel == CTX_GENERAL:
                    prof.context_channel = CTX_NAME
                if profiles[i + 1].context_channel == CTX_GENERAL:
                    profiles[i + 1].context_channel = CTX_NAME
            elif lex.char_active(ch, "FEAT_SURNAME"):
                prof.feature_ids.append(FEATURE_NODES["FEAT_SURNAME"])

            if is_cjk_ideograph(ch):
                if self.is_rare_char(ch):
                    prof.feature_ids.append(FEATURE_NODES["FEAT_RARE_CHAR"])
                    if prof.context_channel == CTX_GENERAL:
                        prof.context_channel = CTX_NAME
                else:
                    prof.feature_ids.append(FEATURE_NODES["FEAT_COMMON_CHAR"])
                if self.estimate_high_stroke(ch):
                    prof.feature_ids.append(FEATURE_NODES["FEAT_HIGH_STROKE"])
                if lex.char_active(ch, "FEAT_RADICAL_PERSON"):
                    prof.feature_ids.append(FEATURE_NODES["FEAT_RADICAL_PERSON"])
                if lex.char_active(ch, "FEAT_RADICAL_PLACE"):
                    prof.feature_ids.append(FEATURE_NODES["FEAT_RADICAL_PLACE"])

            prof.feature_ids = list(dict.fromkeys(prof.feature_ids))
            i += 1

        return SentenceAnalysis(
            text=text,
            profiles=profiles,
            phone_spans=phone_spans,
            clause_boundaries=clause_bounds,
            has_negation_or_override=has_neg_or_override,
            has_sender_interference=has_sender,
        )

    @staticmethod
    def _find_phrase_spans(text: str, phrases: List[str]) -> List[Tuple[int, int]]:
        spans: List[Tuple[int, int]] = []
        occupied = [False] * len(text)
        for ph in sorted(phrases, key=len, reverse=True):
            start = 0
            while True:
                idx = text.find(ph, start)
                if idx == -1:
                    break
                end = idx + len(ph)
                if not any(occupied[idx:end]):
                    spans.append((idx, end))
                    for p in range(idx, end):
                        occupied[p] = True
                start = idx + 1
        spans.sort(key=lambda x: x[0])
        return spans