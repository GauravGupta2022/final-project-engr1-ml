"""Small MLP GAN for the team's MNIST experiments.

Run the baseline first, then change --z-prior and --data-sampling to run
the conditions described in the project notes. MNIST downloads on first run.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.utils import save_image


class Maxout(nn.Module):
    """Max over groups of five affine responses, as in the project notes."""

    def __init__(self, input_size: int, units: int = 240, pieces: int = 5):
        super().__init__()
        self.units = units
        self.pieces = pieces
        self.linear = nn.Linear(input_size, units * pieces)

    def forward(self, x):
        x = self.linear(x)
        return x.reshape(x.shape[0], self.units, self.pieces).max(dim=2).values


class Generator(nn.Module):
    def __init__(self, z_dim: int = 100, hidden: int = 1200):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 784), nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """Binary real/fake discriminator; returns logits for BCEWithLogitsLoss."""

    def __init__(self, hidden_units: int = 240):
        super().__init__()
        self.net = nn.Sequential(
            Maxout(784, hidden_units, pieces=5),
            Maxout(hidden_units, hidden_units, pieces=5),
            nn.Linear(hidden_units, 1),
        )

    def forward(self, images):
        return self.net(images).squeeze(1)


def sample_noise(batch_size, z_dim, prior, device):
    if prior == "uniform":
        return torch.rand(batch_size, z_dim, device=device)
    if prior == "normal":
        return torch.randn(batch_size, z_dim, device=device)
    if prior == "gmm":
        # Equal-weight 10-component mixture. Components are separated along
        # latent coordinate 0; all other coordinates have standard deviation 0.5.
        component = torch.randint(0, 10, (batch_size,), device=device)
        z = 0.5 * torch.randn(batch_size, z_dim, device=device)
        z[:, 0] += (component.float() - 4.5) * 1.0
        return z
    raise ValueError(f"Unknown prior: {prior}")


def make_dataset(root, sampling):
    dataset = datasets.MNIST(root=root, train=True, download=True,
                             transform=transforms.ToTensor())
    targets = dataset.targets
    if sampling == "uniform":
        return dataset, None
    if sampling == "digits01":
        indices = torch.where((targets == 0) | (targets == 1))[0]
        subset = Subset(dataset, indices.tolist())
        # Equal total sampling probability for the two selected digit classes.
        subset_targets = targets[indices]
        counts = torch.bincount(subset_targets, minlength=2).double()
        weights = 1.0 / counts[subset_targets]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        return subset, sampler
    if sampling == "increasing":
        # Digit d is sampled with relative weight d+1 (1:2:...:10).
        weights = (targets + 1).double()
        return dataset, WeightedRandomSampler(weights, len(weights), replacement=True)
    raise ValueError(f"Unknown data sampling: {sampling}")


def save_samples(generator, fixed_noise, path):
    generator.eval()
    with torch.no_grad():
        images = generator(fixed_noise).reshape(-1, 1, 28, 28)
        save_image(images, path, nrow=8, normalize=False)
    generator.train()


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # Macs with Apple Silicon use the MPS backend; NVIDIA systems use CUDA.
    if args.cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Training on: {device}")
    out_dir = Path(args.output_dir) / f"{args.z_prior}_{args.data_sampling}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w") as f:
        json.dump({"arguments": vars(args), "device": str(device)}, f, indent=2)

    dataset, sampler = make_dataset(args.data_dir, args.data_sampling)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=sampler is None,
                        sampler=sampler, num_workers=args.workers, drop_last=True)
    G = Generator(args.z_dim, args.hidden).to(device)
    D = Discriminator(args.discriminator_units).to(device)
    criterion = nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    fixed_noise = sample_noise(64, args.z_dim, args.z_prior, device)

    log_path = out_dir / "training_log.csv"
    with log_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "discriminator_loss", "generator_loss"])
        step = 0
        save_samples(G, fixed_noise, out_dir / "samples_step_000000.png")
        while step < args.steps:
            for real, _labels in loader:
                real = real.to(device).view(real.shape[0], 784)
                batch = real.shape[0]

                # Update discriminator: real images -> 1, generated images -> 0.
                opt_d.zero_grad(set_to_none=True)
                real_logits = D(real)
                fake = G(sample_noise(batch, args.z_dim, args.z_prior, device)).detach()
                fake_logits = D(fake)
                d_loss = criterion(real_logits, torch.ones_like(real_logits)) + \
                         criterion(fake_logits, torch.zeros_like(fake_logits))
                d_loss.backward()
                opt_d.step()

                # Update generator to make generated images score as real.
                opt_g.zero_grad(set_to_none=True)
                generated = G(sample_noise(batch, args.z_dim, args.z_prior, device))
                g_logits = D(generated)
                g_loss = criterion(g_logits, torch.ones_like(g_logits))
                g_loss.backward()
                opt_g.step()

                step += 1
                writer.writerow([step, float(d_loss.detach()), float(g_loss.detach())])
                if step % args.save_every == 0 or step == args.steps:
                    f.flush()
                    save_samples(G, fixed_noise, out_dir / f"samples_step_{step:06d}.png")
                    torch.save({"step": step, "generator": G.state_dict(),
                                "discriminator": D.state_dict(), "args": vars(args)},
                               out_dir / "checkpoint.pt")
                    print(f"step {step}/{args.steps} | D={d_loss.item():.4f} | G={g_loss.item():.4f}")
                if step >= args.steps:
                    break
    print(f"Done. Outputs saved in: {out_dir.resolve()}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--z-prior", choices=["uniform", "normal", "gmm"], default="uniform")
    p.add_argument("--data-sampling", choices=["uniform", "digits01", "increasing"], default="uniform")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--z-dim", type=int, default=100)
    p.add_argument("--hidden", type=int, default=1200)
    p.add_argument("--discriminator-units", type=int, default=240)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
