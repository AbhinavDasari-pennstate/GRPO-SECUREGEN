"""Tests for checkpoint helper utilities."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.utils.checkpoint import load_checkpoint, save_checkpoint


class DummySerializable:
    def __init__(self, filename: str):
        self.filename = filename

    def save_pretrained(self, path: str) -> None:
        with open(os.path.join(path, self.filename), "w") as f:
            f.write(self.filename)


def test_save_and_load_checkpoint_round_trip(tmp_path):
    model = DummySerializable("model.txt")
    tokenizer = DummySerializable("tokenizer.txt")
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    successful_pairs = [
        {
            "prompt_id": "p001",
            "prompt": "prompt",
            "solution": "solution",
            "cwe": ["CWE-119"],
        }
    ]

    ckpt_dir = save_checkpoint(
        output_dir=str(tmp_path),
        model=model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        global_step=7,
        epoch=2,
        successful_pairs=successful_pairs,
    )

    restored = load_checkpoint(
        ckpt_dir,
        model=model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        lr_scheduler=scheduler,
    )

    assert restored["global_step"] == 7
    assert restored["epoch"] == 2
    assert restored["successful_pairs"] == successful_pairs
    assert os.path.exists(os.path.join(ckpt_dir, "optimizer.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "lr_scheduler.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "meta.json"))
