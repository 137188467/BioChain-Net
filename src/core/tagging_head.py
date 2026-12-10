"""可学习字符级槽位标注头 (Learnable Slot Tagging Head)。

以脉冲网络激活与底层特征为输入，训练一个单隐层 MLP 读出头，对每个字符位置预测槽位标签
（O 之外 + 6 个字段），从而由**学习**决定字段边界，取代阈值切段或正则。

输入特征 [n, num_slots*4 + num_features]（默认 6*4 + 64 = 88 维）：
  - 6 维：当前字符在各槽位门控下的脉冲汇聚电位 accum_s[nid_p]
  - 6 维：当前字符→各槽位的学习突触权重 w(nid_p -> slot_s)
  - 6 维：左邻字符→各槽位突触权重（边界上下文）
  - 6 维：右邻字符→各槽位突触权重（边界上下文）
  - 64 维：底层特征激活 one-hot（数字/省市区后缀/地址标记/姓氏/生僻字等，对未见字符可泛化）
前 24 维来自神经激活，后 64 维来自底层特征层。头参数 W1[88 x 64], W2[64 x 7]
用监督交叉熵 + Adam 学习（24 维线性读出头已被证伪，演进见类内说明与设计文档第十二章）。
"""

from __future__ import annotations

from typing import List, Optional, Tuple
from functools import lru_cache
import torch

from src.features.text_normalizer import to_simplified, fullwidth_to_halfwidth


class SlotTaggingHead:
    """可训练非线性（单隐层 MLP）槽位标注头。

    线性读出头已被实验证伪（无法表达地址长 span 边界），改为
    feat -> ReLU(hidden) -> softmax 的两层非线性头，仍完全由学习决定边界。
    """

    def __init__(self, num_slots: int = 6, device: Optional[torch.device] = None,
                 lr: float = 1e-3, num_features: int = 64, hidden: int = 64,
                 arch: str = "mlp") -> None:
        self.num_slots = num_slots
        self.num_labels = num_slots + 1  # 0 = O
        self.num_features = num_features
        self.feat_dim = num_slots * 4 + num_features
        self.hidden = hidden
        self.arch = arch
        self.device = device or torch.device("cpu")
        self.lr = lr
        self.W1 = torch.zeros(self.feat_dim, hidden, device=self.device, requires_grad=True)
        self.b1 = torch.zeros(hidden, device=self.device, requires_grad=True)
        self.W2 = torch.zeros(hidden, self.num_labels, device=self.device, requires_grad=True)
        self.b2 = torch.zeros(self.num_labels, device=self.device, requires_grad=True)
        with torch.no_grad():
            self.W1.normal_(0.0, 0.1)
            self.W2.normal_(0.0, 0.1)
        self._extra_params: List[torch.Tensor] = []
        self._build_opt()
        self._opt_steps = 0

    def _build_opt(self) -> None:
        self._opt = torch.optim.Adam(
            [self.W1, self.b1, self.W2, self.b2] + list(self._extra_params), lr=self.lr)

    def attach_extra_params(self, params: List[torch.Tensor]) -> None:
        """挂载需端到端联合训练的参数（如可学习字符嵌入），重建联合优化器."""
        self._extra_params = list(params)
        self._build_opt()

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        h = torch.relu(features @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> List[int]:
        if features.numel() == 0:
            return []
        return self.logits(features).argmax(dim=-1).tolist()

    @torch.no_grad()
    def probs(self, features: torch.Tensor) -> torch.Tensor:
        if features.numel() == 0:
            return torch.zeros(0, self.num_labels)
        return torch.softmax(self.logits(features), dim=-1)

    def train_step(self, features: torch.Tensor, labels: List[int]) -> float:
        if features.numel() == 0 or not labels:
            return 0.0
        target = torch.tensor(labels, dtype=torch.long, device=self.device)
        logits = self.logits(features)
        loss = torch.nn.functional.cross_entropy(logits, target)
        self._opt.zero_grad()
        loss.backward()
        self._opt.step()
        self._opt_steps += 1
        return float(loss.item())

    def compatible(self, state: dict) -> bool:
        if state.get("arch") != self.arch:
            return False
        return (tuple(state["W1"].shape) == tuple(self.W1.shape)
                and tuple(state["W2"].shape) == tuple(self.W2.shape))

    def state_dict(self) -> dict:
        return {"arch": self.arch, "W1": self.W1.detach().cpu(), "b1": self.b1.detach().cpu(),
                "W2": self.W2.detach().cpu(), "b2": self.b2.detach().cpu(),
                "num_slots": self.num_slots, "num_features": self.num_features,
                "hidden": self.hidden, "steps": self._opt_steps}

    def load_state_dict(self, state: dict) -> None:
        self.W1 = state["W1"].to(self.device).clone().requires_grad_(True)
        self.b1 = state["b1"].to(self.device).clone().requires_grad_(True)
        self.W2 = state["W2"].to(self.device).clone().requires_grad_(True)
        self.b2 = state["b2"].to(self.device).clone().requires_grad_(True)
        self._build_opt()
        self._opt_steps = int(state.get("steps", 0))


def build_features(
    pos_to_neuron: List[int],
    slot_potentials: dict,
    slot_order: List[str],
    get_synapse_weight,
    slot_cids: List[int],
    profiles=None,
    num_features: int = 64,
    get_weights_batch=None,
) -> torch.Tensor:
    """从神经激活构造每位置特征张量 [n, ns*4 + num_features]（向量化，低 CPU-GPU 同步）.

    前 ns*4 维：各槽位脉冲电位 + 字符→槽位突触权重 + 左右邻接权重（学习信号）；
    后 num_features 维：底层特征激活（数字/省市区后缀/地址标记/姓氏等，对未见字符可泛化）。
    """
    n = len(pos_to_neuron)
    ns = len(slot_order)
    feats = torch.zeros(n, ns * 4 + num_features)
    if n == 0:
        return feats
    device = slot_potentials[slot_order[0]].device
    pos_ids = torch.tensor(pos_to_neuron, dtype=torch.long, device=device)
    zero1 = torch.zeros(1)
    for s, slot_name in enumerate(slot_order):
        accum = slot_potentials[slot_name]
        feats[:, s] = accum[pos_ids].detach().cpu()
        if get_weights_batch is not None:
            assoc = get_weights_batch(pos_ids, slot_cids[s]).detach().cpu()
        else:
            assoc = torch.tensor([get_synapse_weight(nid, slot_cids[s]) for nid in pos_to_neuron])
        feats[:, ns + s] = assoc
        feats[:, 2 * ns + s] = torch.cat([zero1, assoc[:-1]])
        feats[:, 3 * ns + s] = torch.cat([assoc[1:], zero1])
    if profiles is not None:
        rows: List[int] = []
        cols: List[int] = []
        for p in range(n):
            for fid in profiles[p].feature_ids:
                if 0 <= fid < num_features:
                    rows.append(p)
                    cols.append(ns * 4 + fid)
        if rows:
            feats[torch.tensor(rows), torch.tensor(cols)] = 1.0
    return feats


def build_features_pure(
    pos_to_neuron: List[int],
    slot_potentials: dict,
    slot_order: List[str],
    get_weights_batch,
    slot_cids: List[int],
    embedding,
) -> torch.Tensor:
    """纯神经每位置特征 [n, ns*4 + emb_dim]：脉冲电位 + 字符→槽位权重 + 左右邻权重 + 可学习字符嵌入。

    不含任何规则特征 one-hot；嵌入 lookup 保留梯度，供端到端训练。
    """
    n = len(pos_to_neuron)
    ns = len(slot_order)
    device = embedding.weight.device
    if n == 0:
        return torch.zeros(0, ns * 4 + embedding.dim, device=device)
    pos_ids = torch.tensor(pos_to_neuron, dtype=torch.long, device=device)
    zero1 = torch.zeros(1, device=device)
    neural = torch.zeros(n, ns * 4, device=device)
    for s, slot_name in enumerate(slot_order):
        accum = slot_potentials[slot_name].to(device)
        neural[:, s] = accum[pos_ids].detach()
        assoc = get_weights_batch(pos_ids, slot_cids[s]).detach().to(device)
        neural[:, ns + s] = assoc
        neural[:, 2 * ns + s] = torch.cat([zero1, assoc[:-1]])
        neural[:, 3 * ns + s] = torch.cat([assoc[1:], zero1])
    emb = embedding.lookup(pos_ids)
    return torch.cat([neural, emb], dim=1)


@lru_cache(maxsize=8192)
def _canon_char(ch: str) -> str:
    """单字符正字法映射（全角→半角、繁→简），仅用于训练金标对齐，不作用于网络输入."""
    return to_simplified(fullwidth_to_halfwidth(ch))


def align_span_positions(text: str, span: str) -> Optional[List[int]]:
    """在 raw 文本中定位金标 span：逐字符正字法映射(全角→半角/繁→简)构建规范流+位置映射，
    跳过噪声/空白/标点后精确子串匹配(rfind)，返回 raw 字符位置。
    用精确匹配而非贪心子序列，避免电话数字被误配到地址门牌数字。"""
    span = str(span).strip()
    if not span:
        return None
    canon: List[str] = []
    idxmap: List[int] = []
    for ri, ch in enumerate(text):
        for c in _canon_char(ch):
            o = ord(c)
            if c.isalnum() or 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2FA1F:
                canon.append(c)
                idxmap.append(ri)
    cs = "".join(canon)
    pos = cs.rfind(span)
    if pos == -1:
        return None
    return idxmap[pos:pos + len(span)]


def labels_from_annotations(
    text: str,
    annotations: dict,
    slot_order: List[str],
) -> List[int]:
    """由标注 span 生成每位置金标标签（0=O，1..6）；raw 文本下按字符等价对齐到 raw 位置."""
    n = len(text)
    labels = [0] * n
    # 先标地址子字段，再标电话/姓名（姓名/电话优先级高，覆盖重叠）
    priority = ["province", "city", "district", "detail_address", "phone", "recipient_name"]
    for field in priority:
        if field not in slot_order:
            continue
        span = str(annotations.get(field, "")).strip()
        if not span:
            continue
        positions = align_span_positions(text, span)
        if not positions:
            continue
        lab = slot_order.index(field) + 1
        for p in positions:
            if p < n:
                labels[p] = lab
    return labels


def spans_from_labels(
    labels: List[int],
    slot_order: List[str],
) -> dict:
    """把逐位置标签聚合成各槽位的连续 span（取最长的同标签段）."""
    result = {name: (None, None) for name in slot_order}
    best_len = {name: 0 for name in slot_order}
    n = len(labels)
    i = 0
    while i < n:
        lab = labels[i]
        j = i
        while j < n and labels[j] == lab:
            j += 1
        if lab > 0:
            name = slot_order[lab - 1]
            length = j - i
            if length > best_len[name]:
                best_len[name] = length
                result[name] = (i, j)
        i = j
    return result


def labels_from_annotations_bio(
    text: str,
    annotations: dict,
    slot_order: List[str],
) -> List[int]:
    """BIO 金标：0=O，B-field=1+2k，I-field=2+2k；raw 文本按字符等价对齐，连续段标 B/I."""
    n = len(text)
    labels = [0] * n
    priority = ["province", "city", "district", "detail_address", "phone", "recipient_name"]
    for field in priority:
        if field not in slot_order:
            continue
        span = str(annotations.get(field, "")).strip()
        if not span:
            continue
        positions = align_span_positions(text, span)
        if not positions:
            continue
        k = slot_order.index(field)
        b_tag, i_tag = 1 + 2 * k, 2 + 2 * k
        prev = None
        for p in positions:
            if p >= n:
                continue
            labels[p] = b_tag if (prev is None or p != prev + 1) else i_tag
            prev = p
    return labels


def spans_from_bio(labels: List[int], slot_order: List[str]) -> dict:
    """从 BIO 标签解析各字段 span（B 起 I 续），每字段取最长段."""
    result = {name: (None, None) for name in slot_order}
    best = {name: 0 for name in slot_order}
    n = len(labels)
    i = 0
    while i < n:
        lab = labels[i]
        if lab > 0 and lab % 2 == 1:
            k = (lab - 1) // 2
            if k < len(slot_order):
                name = slot_order[k]
                j = i + 1
                while j < n and labels[j] == lab + 1:
                    j += 1
                if j - i > best[name]:
                    best[name] = j - i
                    result[name] = (i, j)
                i = j
                continue
        i += 1
    return result


def labels_per_slot(text: str, annotations: dict, slot_order: List[str]) -> List[List[int]]:
    """逐槽位独立 BIO 金标 [n, ns]（每槽位 0=O/1=B/2=I），槽位间互不覆盖。

    直辖市省=市共享 span 时，同一位置可同时被省槽位与市槽位标注。
    """
    n = len(text)
    ns = len(slot_order)
    labels = [[0] * ns for _ in range(n)]
    for k, field in enumerate(slot_order):
        span = str(annotations.get(field, "")).strip()
        if not span:
            continue
        positions = align_span_positions(text, span)
        if not positions:
            continue
        prev = None
        for p in positions:
            if p >= n:
                continue
            labels[p][k] = 1 if (prev is None or p != prev + 1) else 2
            prev = p
    return labels


def spans_per_slot(labels: List[List[int]], slot_order: List[str]) -> dict:
    """从逐槽位 BIO 标签 [n, ns] 解析各字段 span（B 起 I 续），每字段取最长段."""
    result = {name: (None, None) for name in slot_order}
    best = {name: 0 for name in slot_order}
    n = len(labels)
    for k, name in enumerate(slot_order):
        i = 0
        while i < n:
            if labels[i][k] == 1:
                j = i + 1
                while j < n and labels[j][k] == 2:
                    j += 1
                if j - i > best[name]:
                    best[name] = j - i
                    result[name] = (i, j)
                i = j
            else:
                i += 1
    return result