from pathlib import Path
import torch


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_query(raw_query, max_len=1500):
    return ("Instruct: Given a coding task description, retrieve the most relevant "
            "skill document that would help an agent complete the task\nQuery:" + raw_query[:max_len])


def last_token_pool(hidden, mask):
    positions = torch.arange(mask.size(1), device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).amax(dim=1)
    return hidden[torch.arange(len(hidden), device=hidden.device), last]

