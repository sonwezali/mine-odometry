"""Offline training entrypoint for the LiDAR degeneracy variance predictor."""

import torch


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ml/train.py stub — PyTorch {torch.__version__} using device: {device}")


if __name__ == "__main__":
    main()
