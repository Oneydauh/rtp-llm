"""Validate the long-request fixtures before accepting a paired ARM capture."""
import hashlib
import json
import struct
from pathlib import Path


INPUT = "ba6a5e4d28d7dc1a743354919c00be1d8fae404ef6e45500363093d6824829d6"
CASES = {
    "long_uncached": (0, [1606, 305, 270, 41273, 515, 3530, 294], [6394, 8331]),
    "long_cache_hit": (512, [1606, 305, 270, 41273, 515, 3530], [16, 294]),
}


def validate_responses(output_directory):
    seen = {}
    for case, (reuse, prefix, candidates) in CASES.items():
        record = json.loads((Path(output_directory) / (case + ".json")).read_text())["actual"]
        ids = record["input_ids"]
        if len(ids) == 1 and isinstance(ids[0], list):
            ids = ids[0]
        if len(ids) != 783 or hashlib.sha256(struct.pack("<783i", *ids)).hexdigest() != INPUT:
            raise ValueError(case + ": wrong input")
        if record["aux_info"]["prefill_total_reuse_len"] != reuse:
            raise ValueError(case + ": wrong measured prefix reuse")
        outputs, = record["output_ids"]
        if len(outputs) <= len(prefix) or outputs[:len(prefix)] != prefix:
            raise ValueError(case + ": divergent earlier history; not the requested comparison")
        seen[case] = {"position": len(prefix) + 1, "candidates": candidates,
                      "actual": outputs[len(prefix)], "measured_reuse": reuse}
    return seen


def capture_row(case, committed, verified_draft, target_logits, measured_reuse):
    """Rows predict the next token after committed + the first r draft tokens."""
    import torch
    reuse, prefix, candidates = CASES[case]
    if reuse != measured_reuse or len(committed) < 783:
        raise ValueError("cache or request mismatch")
    digest = hashlib.sha256(struct.pack("<783i", *committed[:783])).hexdigest()
    if digest != INPUT:
        raise ValueError("unrelated prompt")
    row = 783 + len(prefix) - len(committed)
    if not 0 <= row <= len(verified_draft):
        return None
    if committed[783:] + verified_draft[:row] != prefix:
        return None
    if target_logits.ndim != 2 or target_logits.shape[0] != 1 + len(verified_draft):
        raise ValueError("target verify rows do not match draft")
    values = target_logits[row, candidates].detach().float()
    if not torch.isfinite(values).all().item():
        raise ValueError("nonfinite target scores")
    return {"row": row, "token_ids": candidates, "logits": values.cpu().tolist(),
            "position": len(prefix) + 1, "measured_reuse": reuse}
