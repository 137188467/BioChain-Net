"""可学习字符级槽位标注头 (Learnable Slot Tagging Head)。

以脉冲网络的激活为输入特征，训练一个 softmax 线性读出头，对每个字符位置预测槽位标签
（O 之外 + 6 个字段），从而由**学习**决定字段边界，取代阈值切段或正则。

输入特征（全部来自神经激活，无规则）：
  - 6 维：当前字符在各槽位门控下的脉冲汇聚电位 accum_s[nid_p]
  - 6 维：当前字符→各槽位的学习突触权重 w(nid_p -> slot_s)
  - 6 维：左邻字符→各槽位突触权重（边界上下文）
  - 6 维：右邻字符→各槽位突触权重（边界上下文）
共 24 维。头参数 W[24 x 7], b[7] 用监督交叉熵 + SGD 学习。
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import torch


class SlotTaggingHead:
    """可训练非线性（单隐层 MLP）槽位标注头。

    线性读出头已被实验证伪（无法表达地址长 span 边界），改为
    feat -> ReLU(hidden) -> softmax 的两层非线性头，仍完全由学习决定边界。
    """

    def __init__(self, num_slots: int = 6, device: Optional[torch.device] = None,
                 lr: float = 1e-3, num_features: int = 64, hidden: int = 64) -> None:
        self.num_slots = num_slots
        self.num_labels = num_slots + 1  # 0 = O
        self.num_features = num_features
        self.feat_dim = num_slots * 4 + num_features
        self.hidden = hidden
        self.device = device or torch.device("cpu")
        self.lr = lr
        self.W1 = torch.zeros(self.feat_dim, hidden, device=self.device, requires_grad=True)
        self.b1 = torch.zeros(hidden, device=self.device, requires_grad=True)
        self.W2 = torch.zeros(hidden, self.num_labels, device=self.device, requires_grad=True)
        self.b2 = torch.zeros(self.num_labels, device=self.device, requires_grad=True)
        with torch.no_grad():
            self.W1.normal_(0.0, 0.1)
            self.W2.normal_(0.0, 0.1)
        self._opt = torch.optim.Adam([self.W1, self.b1, self.W2, self.b2], lr=lr)
        self._opt_steps = 0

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
        if state.get("arch") != "mlp":
            return False
        return (tuple(state["W1"].shape) == tuple(self.W1.shape)
                and tuple(state["W2"].shape) == tuple(self.W2.shape))

    def state_dict(self) -> dict:
        return {"arch": "mlp", "W1": self.W1.detach().cpu(), "b1": self.b1.detach().cpu(),
                "W2": self.W2.detach().cpu(), "b2": self.b2.detach().cpu(),
                "num_slots": self.num_slots, "num_features": self.num_features,
                "hidden": self.hidden, "steps": self._opt_steps}

    def load_state_dict(self, state: dict) -> None:
        self.W1 = state["W1"].to(self.device).clone().requires_grad_(True)
        self.b1 = state["b1"].to(self.device).clone().requires_grad_(True)
        self.W2 = state["W2"].to(self.device).clone().requires_grad_(True)
        self.b2 = state["b2"].to(self.device).clone().requires_grad_(True)
        self._opt = torch.optim.Adam([self.W1, self.b1, self.W2, self.b2], lr=self.lr)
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


def labels_from_annotations(
    text: str,
    annotations: dict,
    slot_order: List[str],
) -> List[int]:
    """由标注 span 生成每位置金标标签（0=O，1..6 对应 slot_order）."""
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
        idx = text.rfind(span)
        if idx == -1:
            continue
        lab = slot_order.index(field) + 1
        for p in range(idx, min(n, idx + len(span))):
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