import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import torch
import yaml

from trajan.trainer import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cnn_embed.yaml")
    parser.add_argument("--resume", default=None, metavar="CKPT",
                        help="path to a checkpoint to resume training from")
    args = parser.parse_args()

    print(f"CUDA available: {torch.cuda.is_available()}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run(cfg, resume_from=args.resume)
