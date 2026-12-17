"""Deterministic UTF-8 Boundary-Aware Variable-Length Patcher (BioChain-Net V3.0).

STRICT COMPLIANCE:
- Zero regex, zero external tokenizer, zero `.item()` / `.cpu()` / `.tolist()` syncs.
- Pure RFC 3629 UTF-8 bit-pattern state machine in vectorized PyTorch tensor ops:
  - Control tokens (>= 256): 1-token patch, closes immediately.
  - Consecutive ASCII (0..127): grouped up to `max_ascii_patch` (default 4) bytes,
    never crossing into non-ASCII/control bytes.
  - Multi-byte UTF-8 (2B: 0xC2..0xDF, 3B CJK: 0xE0..0xEF, 4B Emoji/Ext: 0xF0..0xF7):
    each complete Unicode codepoint forms its own isolated 4-byte padded slot.
"""

from __future__ import annotations

import torch


def compute_utf8_boundary_plan(
    input_ids: torch.Tensor,
    max_ascii_patch: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly causal UTF-8 boundary patch assignments for input_ids [B, T].

    Returns:
        patch_id: [B, T] long, 0-based patch index for each byte
        offset_in_patch: [B, T] long, slot offset in {0, 1, 2, 3}
        closes_at_t: [B, T] bool, True iff patch_id[t] is guaranteed closed at byte t
            using ONLY bytes 0..t (never peeks at t+1)
        is_patch_start: [B, T] bool, True iff byte t starts a new patch
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)

    is_ctrl = input_ids >= 256
    is_ascii = input_ids < 128
    is_cont = (input_ids >= 128) & (input_ids < 192)
    is_lead_2 = (input_ids >= 192) & (input_ids < 224)
    is_lead_3 = (input_ids >= 224) & (input_ids < 240)
    is_lead_4 = (input_ids >= 240) & (input_ids < 256)
    is_lead = is_lead_2 | is_lead_3 | is_lead_4

    # Expected byte length for UTF-8 lead bytes (0 for non-lead)
    lead_expected = (
        is_lead_2.long() * 2 + is_lead_3.long() * 3 + is_lead_4.long() * 4
    )

    # Track the most recent non-ASCII position to compute consecutive ASCII run index
    neg_one = torch.full_like(pos, -1)
    last_non_ascii = torch.where(~is_ascii, pos, neg_one).cummax(dim=1).values
    ascii_run_idx = pos - last_non_ascii - 1  # 0, 1, 2, 3, 4, ... for ASCII bytes

    # Track the most recent non-continuation byte so we know if a continuation byte
    # validly belongs to an active UTF-8 lead byte (within its expected length 2..4)
    last_non_cont = torch.where(~is_cont, pos, neg_one).cummax(dim=1).values
    safe_lead_pos = last_non_cont.clamp(min=0)
    active_lead_len = lead_expected.gather(1, safe_lead_pos)
    dist_from_lead = pos - last_non_cont
    valid_cont = is_cont & (last_non_cont >= 0) & (dist_from_lead < active_lead_len)

    # A byte starts a new patch if:
    # - it is a control token, OR
    # - it is a UTF-8 lead byte, OR
    # - it is an ASCII byte at index 0, 4, 8, ... of a consecutive ASCII run, OR
    # - it is an orphaned/invalid continuation byte (safe fallback)
    is_patch_start = (
        is_ctrl
        | is_lead
        | (is_ascii & ((ascii_run_idx % max_ascii_patch) == 0))
        | (is_cont & (~valid_cont))
    )
    if seq_len > 0:
        is_patch_start = is_patch_start.clone()
        is_patch_start[:, 0] = True

    patch_id = torch.cumsum(is_patch_start.long(), dim=1) - 1
    patch_start_pos = torch.where(is_patch_start, pos, torch.zeros_like(pos)).cummax(dim=1).values
    offset_in_patch = (pos - patch_start_pos).clamp(min=0, max=3)

    # Strictly causal closure check using ONLY bytes 0..t:
    # - control token: closes immediately
    # - ASCII byte at offset (max_ascii_patch - 1): closes immediately
    # - valid continuation byte reaching (active_lead_len - 1): closes immediately
    # - orphaned continuation byte: closes immediately
    closes_at_t = (
        is_ctrl
        | (is_ascii & (offset_in_patch == (max_ascii_patch - 1)))
        | (valid_cont & (dist_from_lead == (active_lead_len - 1)))
        | (is_cont & (~valid_cont))
    )
    return patch_id, offset_in_patch, closes_at_t, is_patch_start
