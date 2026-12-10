"""可学习特征词表 (Learnable Feature Lexicon)。

核心原则：词表不再是硬编码成员判定，而是网络的**初始突触先验**。
- 每个 (字符/短语, 特征) 关联一个可学习权重，初始由先验词表播种。
- 特征是否激活由 `权重 >= 阈值` 决定，而非 `字符 in 词表`。
- 训练时通过监督信号（标注 span）与共现强化改写权重：用得多的加强、未用的衰减，
  新字符/短语也可经学习获得特征，从而泛化到词表之外。

结构性特征（数字 isdigit、标点 Unicode 类别、CJK 区间）不属于词表，仍按字符固有属性计算。
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

# ---- 先验种子（仅用于初始化权重，可被学习改写；不是判定规则）----
_SEED_SINGLE_SURNAMES = (
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾萧田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜"
    "崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"
    "蹇禤姬申扶堵冉宰郦雍璩桑桂濮寿通边扈燕冀郏浦尚农温别庄晏柴瞿充慕连茹习宦艾鱼容古慎戈庾终居衡步都耿满弘匡寇"
    "广禄阙东欧沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空沙乜养鞠须丰巢关蒯相查后荆红游竺权盖益桓"
)
_SEED_COMPOUND_SURNAMES = (
    "欧阳", "太史", "端木", "上官", "司马", "东方", "独孤", "南宫", "万俟", "闻人",
    "夏侯", "诸葛", "尉迟", "公羊", "赫连", "澹台", "皇甫", "宗政", "濮阳", "公冶",
    "申屠", "公孙", "慕容", "仲孙", "钟离", "长孙", "宇文", "司徒", "鲜于", "司空",
    "令狐", "百里", "呼延", "轩辕", "拓跋", "司寇", "巫马", "谷梁", "漆雕",
)
_SEED_PERSON_HINTS = "佳倩俊杰伟伦佑佩佰依俐侣俊俏俗保信俨俭修俯俱俳俸俺俾倌倍们仰仲件任份仿企伊伍伏休众优伙会伞伟传伤伦伪伯估伴伶伸伺似伽佃但位低住佐佑体何佗佘余佚佛作佞佟你佣佩佬佯佰佳佶佻佼使侃侄侈例侍侏侑侔侗供依侠侣侥侦侧侨侩侪侬侮侯侵侣便促俄俊俎俏俐俑俗俘俚俜保俞俟侠信俣俦俨俩俪俭修俯俱俳俸俺俾倕倍倏倒倔倘候倚倜借倡倥倦倨倩倪伦倬倭倮债值倾偃假偈偌偎偏偕做停健偬偶偷偻偾偿傀傅傈傍杰斌彦轩哲涵怡璇瑶瑾瑜琪瑞嘉懿彧赟曌翾睿鑫淼焱垚"
_SEED_PLACE_HINTS = "省市区县州盟旗镇乡街道巷弄胡同栋座幢单元室楼层园院馆场厦城湾港桥滩岛岭峰山河湖海江溪泉沟坡坪坝屯庄寨村堡驿站坊里弄苑邸府寓阁轩亭台榭廊"
_SEED_COMPLEX_RARE = "蹇彧禤靐赟曌翾龘鎏睿懿麟麒鸾凤鹤鹏鲲鳌饕餮魑魅魍魉齾齉馕爨郁骧骥骊骉犇羴鱻矗鑫森淼焱垚"

_SEED_PHRASES: Dict[str, Tuple[str, ...]] = {
    "FEAT_TRIG_RECIPIENT": (
        "收件人是", "收件人:", "收件人：", "收件人", "收货人是", "收货人:", "收货人：", "收货人",
        "收方是", "收方:", "收方：", "接收人", "寄给", "发给", "送给", "送到", "寄往", "发往", "寄到", "发到", "交给",
    ),
    "FEAT_TRIG_SENDER": (
        "寄件人是", "寄件人:", "寄件人：", "寄件人", "发件人是", "发件人:", "发件人：", "发件人",
        "寄方:", "寄方：", "我是", "我叫", "本人是", "本人",
    ),
    "FEAT_TRIG_OVERRIDE": (
        "改寄给", "改发给", "改成寄给", "换成寄给", "改为寄给", "改寄", "改发", "改成", "换成", "改为", "实际寄给", "而是寄给", "新地址是",
    ),
    "FEAT_NEGATION": (
        "不要寄给", "别寄给", "不用寄给", "不要发给", "别发给", "不要寄", "别寄", "不用寄", "不是寄给", "取消寄给", "勿寄", "作废", "不要了",
    ),
    "FEAT_FILLER_WORD": (
        "那个啥", "麻烦一下", "麻烦帮我", "麻烦您", "麻烦", "帮我寄个顺丰", "帮我寄个快递", "帮我发个快递", "帮我寄", "帮我发", "帮我", "请问一下", "请问", "顺便",
        "谢谢啦", "谢谢哈", "谢谢", "一下哈", "快递呗", "呗", "哈", "啦",
    ),
    "FEAT_PHONE_KW": ("手机号", "手机", "电话号码", "联系电话", "电话", "电联", "联系方式", "号码"),
    "FEAT_ADDR_KW": ("详细地址", "收货地址", "收件地址", "地址是", "地址:", "地址：", "地址"),
    "FEAT_NAME_KW": ("姓名是", "姓名:", "姓名：", "名字叫", "名字是"),
    "FEAT_DETAIL_MARKER": (
        "街道", "科技园", "软件园", "工业园", "产业园", "创业园", "大厦", "广场", "中心", "小区", "花园", "大道", "胡同",
        "单元", "号楼", "路", "街", "道", "巷", "弄", "镇", "乡", "号", "栋", "座", "幢", "室", "楼", "层", "园", "苑", "村",
    ),
}


class LearnableLexicon:
    """字符/短语 → 特征 的可学习权重表（词表仅作先验种子）."""

    def __init__(self, threshold: float = 0.5, w_max: float = 2.0, decay: float = 0.995) -> None:
        self.threshold = threshold
        self.w_max = w_max
        self.decay = decay  # 未强化权重的缓慢衰减（用进废退）
        self.char_w: Dict[Tuple[str, str], float] = {}
        self.phrase_w: Dict[Tuple[str, str], float] = {}
        self._seed_priors()

    def _seed_priors(self) -> None:
        for ch in _SEED_SINGLE_SURNAMES:
            self.char_w[(ch, "FEAT_SURNAME")] = 0.8
        for ch in _SEED_PERSON_HINTS:
            self.char_w[(ch, "FEAT_RADICAL_PERSON")] = 0.7
        for ch in _SEED_PLACE_HINTS:
            self.char_w[(ch, "FEAT_RADICAL_PLACE")] = 0.7
        for ch in _SEED_COMPLEX_RARE:
            self.char_w[(ch, "FEAT_RARE_CHAR")] = 0.9
            self.char_w[(ch, "FEAT_HIGH_STROKE")] = 0.8
        for ph in _SEED_COMPOUND_SURNAMES:
            self.phrase_w[(ph, "FEAT_SURNAME")] = 0.85
        for feat, phrases in _SEED_PHRASES.items():
            for ph in phrases:
                self.phrase_w[(ph, feat)] = 0.9

    # ---- 查询（由学习到的权重决定，而非查表）----
    def char_strength(self, ch: str, feat: str) -> float:
        return self.char_w.get((ch, feat), 0.0)

    def char_active(self, ch: str, feat: str) -> bool:
        return self.char_strength(ch, feat) >= self.threshold

    def active_phrases(self, feat: str) -> List[str]:
        return [ph for (ph, f), w in self.phrase_w.items() if f == feat and w >= self.threshold]

    def compound_surnames(self) -> List[str]:
        return self.active_phrases("FEAT_SURNAME")

    # ---- 学习（软上限强化 + 用进废退衰减）----
    def reinforce_char(self, ch: str, feat: str, lr: float, signal: float = 1.0) -> None:
        key = (ch, feat)
        old = self.char_w.get(key, 0.0)
        self.char_w[key] = min(self.w_max, old + lr * signal * max(0.0, 1.0 - old / self.w_max))

    def reinforce_phrase(self, ph: str, feat: str, lr: float, signal: float = 1.0) -> None:
        key = (ph, feat)
        old = self.phrase_w.get(key, 0.0)
        self.phrase_w[key] = min(self.w_max, old + lr * signal * max(0.0, 1.0 - old / self.w_max))

    def decay_unused(self, touched: Set[Tuple[str, str]]) -> None:
        for key in list(self.char_w):
            if key not in touched:
                self.char_w[key] *= self.decay

    def learn_from_supervision(self, text: str, annotations: Dict[str, str], lr: float = 0.3) -> None:
        """由标注 span 驱动特征学习：姓名→姓氏/人名特征，地址→地点特征，触发短语共现强化."""
        name = str(annotations.get("recipient_name", "")).strip()
        if name:
            idx = text.rfind(name)
            if idx != -1:
                for k, ch in enumerate(name):
                    self.reinforce_char(ch, "FEAT_RADICAL_PERSON", lr, 0.8)
                    if k == 0:
                        self.reinforce_char(ch, "FEAT_SURNAME", lr, 1.0)
                if len(name) >= 3:
                    self.reinforce_phrase(name[:2], "FEAT_SURNAME", lr, 0.9)
                # 姓名前的触发短语共现强化为收件触发
                for ph in self.active_phrases("FEAT_TRIG_RECIPIENT"):
                    p = text.rfind(ph, 0, idx)
                    if p != -1 and idx - (p + len(ph)) <= 3:
                        self.reinforce_phrase(ph, "FEAT_TRIG_RECIPIENT", lr, 0.6)

        for field in ("detail_address", "province", "city", "district"):
            span = str(annotations.get(field, "")).strip()
            if not span:
                continue
            idx = text.rfind(span)
            if idx == -1:
                continue
            for ch in span:
                self.reinforce_char(ch, "FEAT_RADICAL_PLACE", lr, 0.5)
            for ph in self.active_phrases("FEAT_DETAIL_MARKER"):
                if ph in span:
                    self.reinforce_phrase(ph, "FEAT_DETAIL_MARKER", lr, 0.4)