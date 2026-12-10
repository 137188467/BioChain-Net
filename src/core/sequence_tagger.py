"""纯神经字符级序列标注器 (BiLSTM + 线性链 CRF)。

在「可学习字符嵌入 + 脉冲电位」逐位置特征上加双向 LSTM 编码长程上下文，
CRF 学习标签转移约束（字段连续/边界合法），Viterbi 全局解码。攻地址长 span
边界——逐位置 MLP（仅 ±1 邻字）无法表达的长程依赖由序列模型承担。

全部可学习参数，无规则；与字符嵌入联合 Adam 端到端训练。沿用 7 标签 IO 方案
（0=O，1..6=字段），解码取最长同标签连续段，接口与 SlotTaggingHead 兼容。
"""

from __future__ import annotations

from typing import List, Optional
import torch


class SequenceTagger:
    """BiLSTM 编码 + 线性链 CRF 的字符级槽位标注头（纯神经）."""

    def __init__(self, feat_dim: int = 88, hidden: int = 64, num_slots: int = 6,
                 device: Optional[torch.device] = None, lr: float = 1e-3,
                 use_crf: bool = True, weight_decay: float = 1e-5,
                 dropout: float = 0.1, accum_steps: int = 1) -> None:
        self.feat_dim = feat_dim
        self.hidden = hidden
        self.num_slots = num_slots
        self.num_labels = num_slots + 1  # 0 = O
        self.use_crf = use_crf
        self.device = device or torch.device("cpu")
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout_p = dropout
        self.accum_steps = max(1, accum_steps)
        self.training = True
        self._accum = 0
        self.arch = "bilstm_crf" if use_crf else "bilstm"

        self.lstm = torch.nn.LSTM(feat_dim, hidden, num_layers=1,
                                  bidirectional=True, batch_first=True).to(self.device)
        self.emission = torch.nn.Linear(2 * hidden, self.num_labels).to(self.device)
        if use_crf:
            self.transitions = torch.nn.Parameter(
                torch.zeros(self.num_labels, self.num_labels, device=self.device))
            self.start_trans = torch.nn.Parameter(torch.zeros(self.num_labels, device=self.device))
            self.end_trans = torch.nn.Parameter(torch.zeros(self.num_labels, device=self.device))
        self._extra_params: List[torch.Tensor] = []
        self._build_opt()
        self._opt_steps = 0

    def _all_params(self) -> List[torch.Tensor]:
        p = list(self.lstm.parameters()) + list(self.emission.parameters())
        if self.use_crf:
            p += [self.transitions, self.start_trans, self.end_trans]
        return p + list(self._extra_params)

    def _build_opt(self) -> None:
        self._opt = torch.optim.Adam(self._all_params(), lr=self.lr, weight_decay=self.weight_decay)
        self._opt.zero_grad()

    def attach_extra_params(self, params: List[torch.Tensor]) -> None:
        self._extra_params = list(params)
        self._build_opt()

    def set_lr(self, lr: float) -> None:
        for g in self._opt.param_groups:
            g["lr"] = lr

    def _emissions(self, features: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(features.unsqueeze(0))
        h = torch.nn.functional.dropout(out.squeeze(0), p=self.dropout_p, training=self.training)
        return self.emission(h)  # [n, num_labels]

    def _forward_alg(self, emissions: torch.Tensor) -> torch.Tensor:
        alpha = self.start_trans + emissions[0]
        for t in range(1, emissions.shape[0]):
            alpha = torch.logsumexp(alpha.unsqueeze(1) + self.transitions, dim=0) + emissions[t]
        return torch.logsumexp(alpha + self.end_trans, dim=0)

    def _score(self, emissions: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        score = self.start_trans[tags[0]] + emissions[0, tags[0]]
        for t in range(1, emissions.shape[0]):
            score = score + self.transitions[tags[t - 1], tags[t]] + emissions[t, tags[t]]
        return score + self.end_trans[tags[-1]]

    def _viterbi(self, emissions: torch.Tensor) -> List[int]:
        alpha = self.start_trans + emissions[0]
        backpointers: List[torch.Tensor] = []
        for t in range(1, emissions.shape[0]):
            scores = alpha.unsqueeze(1) + self.transitions
            best_val, best_idx = scores.max(dim=0)
            backpointers.append(best_idx)
            alpha = best_val + emissions[t]
        alpha = alpha + self.end_trans
        path = [int(alpha.argmax().item())]
        for bp in reversed(backpointers):
            path.append(int(bp[path[-1]].item()))
        path.reverse()
        return path

    def train_step(self, features: torch.Tensor, labels: List[int]) -> float:
        if features.numel() == 0 or not labels:
            return 0.0
        self.training = True
        emissions = self._emissions(features)
        tags = torch.tensor(labels, dtype=torch.long, device=self.device)
        if self.use_crf:
            loss = self._forward_alg(emissions) - self._score(emissions, tags)
        else:
            loss = torch.nn.functional.cross_entropy(emissions, tags)
        (loss / self.accum_steps).backward()
        self._accum += 1
        if self._accum % self.accum_steps == 0:
            self._opt.step()
            self._opt.zero_grad()
        self._opt_steps += 1
        return float(loss.item())

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> List[int]:
        if features.numel() == 0:
            return []
        self.training = False
        emissions = self._emissions(features)
        if self.use_crf:
            return self._viterbi(emissions)
        return emissions.argmax(dim=-1).tolist()

    @torch.no_grad()
    def probs(self, features: torch.Tensor) -> torch.Tensor:
        if features.numel() == 0:
            return torch.zeros(0, self.num_labels, device=self.device)
        self.training = False
        return torch.softmax(self._emissions(features), dim=-1)

    def compatible(self, state: dict) -> bool:
        return (state.get("arch") == self.arch
                and int(state.get("feat_dim", -1)) == self.feat_dim
                and int(state.get("hidden", -1)) == self.hidden
                and int(state.get("num_slots", -1)) == self.num_slots
                and bool(state.get("use_crf")) == self.use_crf)

    def state_dict(self) -> dict:
        sd = {"arch": self.arch, "feat_dim": self.feat_dim, "hidden": self.hidden,
              "num_slots": self.num_slots, "use_crf": self.use_crf,
              "lstm": self.lstm.state_dict(), "emission": self.emission.state_dict(),
              "steps": self._opt_steps}
        if self.use_crf:
            sd.update({"transitions": self.transitions.detach().cpu(),
                       "start_trans": self.start_trans.detach().cpu(),
                       "end_trans": self.end_trans.detach().cpu()})
        return sd

    def load_state_dict(self, state: dict) -> None:
        self.lstm.load_state_dict(state["lstm"])
        self.emission.load_state_dict(state["emission"])
        if self.use_crf:
            self.transitions = state["transitions"].to(self.device).clone().requires_grad_(True)
            self.start_trans = state["start_trans"].to(self.device).clone().requires_grad_(True)
            self.end_trans = state["end_trans"].to(self.device).clone().requires_grad_(True)
        self._build_opt()
        self._opt_steps = int(state.get("steps", 0))