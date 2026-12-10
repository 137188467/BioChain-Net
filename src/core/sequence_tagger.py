"""纯神经字符级序列标注器 (BiLSTM + 线性链 CRF)。

在「可学习字符嵌入 + 脉冲电位」逐位置特征上加双向 LSTM 编码长程上下文，
CRF 学习标签转移约束，Viterbi 全局解码。攻地址长 span 边界。

支持三种 scheme：
  - io：统一单标签（0=O，1..num_slots=字段），最长同标签段解码。
  - bio：统一 BIO（0=O，B/I 各字段）。
  - bio_per_slot：逐槽位独立多标签 BIO，每槽位独立 O/B/I + 独立 CRF。
    一个位置可同时属多个槽位——直辖市「北京市」可同时归省与市，修复共享 span。

全部可学习参数，无规则；与字符嵌入联合 Adam 端到端训练。
"""

from __future__ import annotations

from typing import List, Optional
import torch


class SequenceTagger:
    """BiLSTM 编码 + 线性链 CRF 的字符级槽位标注头（纯神经）."""

    def __init__(self, feat_dim: int = 88, hidden: int = 64, num_slots: int = 6,
                 device: Optional[torch.device] = None, lr: float = 1e-3,
                 use_crf: bool = True, weight_decay: float = 1e-5,
                 dropout: float = 0.1, accum_steps: int = 1, scheme: str = "io",
                 slot_weights: Optional[List[float]] = None) -> None:
        self.feat_dim = feat_dim
        self.hidden = hidden
        self.num_slots = num_slots
        self.scheme = scheme
        self.per_slot = (scheme == "bio_per_slot")
        self.num_labels = 3 if self.per_slot else ((1 + 2 * num_slots) if scheme == "bio" else (num_slots + 1))
        self.use_crf = use_crf
        self.device = device or torch.device("cpu")
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout_p = dropout
        self.accum_steps = max(1, accum_steps)
        self.training = True
        self._accum = 0
        self.slot_weights = torch.tensor(slot_weights if slot_weights else [1.0] * num_slots,
                                         dtype=torch.float32, device=self.device)
        suffix = {"bio": "_bio", "bio_per_slot": "_per_slot"}.get(scheme, "")
        self.arch = ("bilstm_crf" if use_crf else "bilstm") + suffix

        self.lstm = torch.nn.LSTM(feat_dim, hidden, num_layers=1,
                                  bidirectional=True, batch_first=True).to(self.device)
        emit_out = num_slots * 3 if self.per_slot else self.num_labels
        self.emission = torch.nn.Linear(2 * hidden, emit_out).to(self.device)
        if use_crf:
            if self.per_slot:
                self.transitions = torch.nn.Parameter(
                    torch.zeros(num_slots, 3, 3, device=self.device))
                self.start_trans = torch.nn.Parameter(torch.zeros(num_slots, 3, device=self.device))
                self.end_trans = torch.nn.Parameter(torch.zeros(num_slots, 3, device=self.device))
            else:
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
        e = self.emission(h)
        if self.per_slot:
            return e.view(e.shape[0], self.num_slots, 3)  # [n, ns, 3]
        return e  # [n, num_labels]

    # ---- 统一单序列 CRF（io / bio）----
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

    # ---- 逐槽位独立 CRF（bio_per_slot）----
    def _forward_alg_ps(self, emissions: torch.Tensor) -> torch.Tensor:
        n = emissions.shape[0]
        parts = []
        for s in range(self.num_slots):
            e = emissions[:, s, :]
            alpha = self.start_trans[s] + e[0]
            for t in range(1, n):
                alpha = torch.logsumexp(alpha.unsqueeze(1) + self.transitions[s], dim=0) + e[t]
            parts.append(torch.logsumexp(alpha + self.end_trans[s], dim=0))
        return torch.stack(parts)

    def _score_ps(self, emissions: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        n = emissions.shape[0]
        parts = []
        for s in range(self.num_slots):
            e = emissions[:, s, :]
            ts = tags[:, s]
            sc = self.start_trans[s, ts[0]] + e[0, ts[0]]
            for t in range(1, n):
                sc = sc + self.transitions[s, ts[t - 1], ts[t]] + e[t, ts[t]]
            parts.append(sc + self.end_trans[s, ts[-1]])
        return torch.stack(parts)

    def _viterbi_ps(self, emissions: torch.Tensor) -> List[List[int]]:
        n = emissions.shape[0]
        result: List[List[int]] = []
        for s in range(self.num_slots):
            e = emissions[:, s, :]
            alpha = self.start_trans[s] + e[0]
            bps: List[torch.Tensor] = []
            for t in range(1, n):
                scores = alpha.unsqueeze(1) + self.transitions[s]
                best_val, best_idx = scores.max(dim=0)
                bps.append(best_idx)
                alpha = best_val + e[t]
            alpha = alpha + self.end_trans[s]
            path = [int(alpha.argmax().item())]
            for bp in reversed(bps):
                path.append(int(bp[path[-1]].item()))
            path.reverse()
            result.append(path)
        return [[result[s][t] for s in range(self.num_slots)] for t in range(n)]

    def train_step(self, features: torch.Tensor, labels) -> float:
        if features.numel() == 0 or not labels:
            return 0.0
        self.training = True
        emissions = self._emissions(features)
        tags = torch.tensor(labels, dtype=torch.long, device=self.device)
        if self.per_slot:
            loss = (self.slot_weights * (self._forward_alg_ps(emissions) - self._score_ps(emissions, tags))).sum()
        elif self.use_crf:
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
    def predict(self, features: torch.Tensor):
        if features.numel() == 0:
            return []
        self.training = False
        emissions = self._emissions(features)
        if self.per_slot:
            return self._viterbi_ps(emissions)
        if self.use_crf:
            return self._viterbi(emissions)
        return emissions.argmax(dim=-1).tolist()

    @torch.no_grad()
    def probs(self, features: torch.Tensor) -> torch.Tensor:
        if features.numel() == 0:
            if self.per_slot:
                return torch.zeros(0, self.num_slots, 3, device=self.device)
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
              "num_slots": self.num_slots, "use_crf": self.use_crf, "scheme": self.scheme,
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