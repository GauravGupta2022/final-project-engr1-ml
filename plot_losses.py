"""Create a loss-curve figure from a GAN run's training_log.csv file."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Example: runs/uniform_uniform")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    with (run_dir / "training_log.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("training_log.csv has no training rows.")

    steps = [int(row["step"]) for row in rows]
    d_loss = [float(row["discriminator_loss"]) for row in rows]
    g_loss = [float(row["generator_loss"]) for row in rows]

    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, d_loss, label="Discriminator loss", alpha=0.9)
    plt.plot(steps, g_loss, label="Generator loss", alpha=0.9)
    plt.xlabel("Training step")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("GAN training losses")
    plt.legend()
    plt.tight_layout()
    output = run_dir / "loss_curve.png"
    plt.savefig(output, dpi=180)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
