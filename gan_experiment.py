import os
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.utils import save_image

def get_default_device():
    if torch.cuda.is_available(): #windows
        print("using Cuda for Windows (good)")
        return torch.device("cuda")
    elif torch.backends.mps.is_available(): #macbook
        print("using MPS for Macbook (good)")
        return torch.device("mps")
    print("using cpu (slow, not good)")
    return torch.device("cpu")

DEVICE = get_default_device()


#################
### Constants ###
#################

#hyperparameters for minibatch SGD 
G_LEARNING_RATE = 0.1 #initial learning rate for generator
D_LEARNING_RATE = 0.1 #tenfold smaller learning rate for discriminator
LR_GAMMA        = 0.998 #exponential decay per epoch (0.01 -> ~0.0022 by epoch 150)
MIN_LR          = 1e-5 #floor so learning rate never decays completely to zero
MOMENTUM        = 0.5 # initial momentum (same as research paper)
D_NUM_PIECES    = 3 #number of pieces per maxout for discriminator

#dropout hyperparameters for discriminator
D_INPUT_DROPOUT = 0.2 #same as paper
D_HIDDEN_DROPOUT = 0.5 #same as paper

D_MAX_NORM = 2.0   #max L2 norm of each weight vector feeding a discriminator unit (hyperparameter to tune, try 1-4)

#model architecture constants
Z_DIM        = 100 #number dimensions for random noise vector
G_H1_NEURONS = 480 #number neurons in first hidden layer for generator
G_H2_NEURONS = 480 #number neurons in second hidden laer for generator
IMAGE_DIM    = 784 #number of pixels per image (28*28)
D_H1_NEURONS = 240 #number neurons in first hidden layer for discriminator
D_H2_NEURONS = 240 #number neurons in second hidden layer for discriminator

'''
Model architecture:
Generator: 100-dim random noise vector -> 480 ReLU -> 480 ReLU -> 784 Sigmoid
Discriminator: 784 -> Maxout(240 x 3) -> Maxout(240 x 3) -> 1 real/fake logit
'''

#Valid priors and MNIST samplings for our 3x3 = 9 trials
VALID_PRIORS = ("uniform", "normal", "gmm")
VALID_SAMPLINGS = ("uniform", "digits01", "increasing")

#Gaussian Mixture Model constants
GMM_COMPONENTS = 10
GMM_COMPONENT_STD = 0.5
GMM_MEANS_SEED = 1234


################################################
### Generator and Discriminator Architecture ###
################################################

class Maxout(nn.Module):
    """Maximum over `pieces` learned affine responses per output unit."""

    def __init__(self, input_size, units, pieces=D_NUM_PIECES):
        super().__init__()
        self.units = units
        self.pieces = pieces
        self.linear = nn.Linear(input_size, units * pieces)

    def forward(self, x):
        x = self.linear(x)
        return x.reshape(x.shape[0], self.units, self.pieces).max(dim=2).values

#generator model
class Generator(nn.Module):
    def __init__(self, z_dim=Z_DIM, hidden1=G_H1_NEURONS, hidden2=G_H2_NEURONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden1),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden1, hidden2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden2, IMAGE_DIM),
            nn.Sigmoid(),
        ) #output pixels are constrained to [0, 1] to match normalized pixel values from MNIST dataset

    def forward(self, z):
        return self.net(z)

#discriminator model
class Discriminator(nn.Module):
    def __init__(self, hidden_units1=D_H1_NEURONS, hidden_units2=D_H2_NEURONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(D_INPUT_DROPOUT),
            Maxout(IMAGE_DIM, hidden_units1, pieces=D_NUM_PIECES),
            nn.Dropout(D_HIDDEN_DROPOUT),
            Maxout(hidden_units1, hidden_units2, pieces=D_NUM_PIECES),
            nn.Dropout(D_HIDDEN_DROPOUT),
            nn.Linear(hidden_units2, 1),
        ) #output is a logit, but this is then fed into sigmoid in future function

    def forward(self, images):
        return self.net(images).squeeze(1)

def init_weights(generator, discriminator, root="data"):
    for m in generator.modules():
        if isinstance(m, nn.Linear):
            nn.init.uniform_(m.weight, -0.05, 0.05); nn.init.zeros_(m.bias)
    for m in discriminator.modules():
        if isinstance(m, nn.Linear):
            nn.init.uniform_(m.weight, -0.005, 0.005); nn.init.zeros_(m.bias)
    # G's output bias = logit of the per-pixel MNIST mean, so G starts near the average digit
    data = datasets.MNIST(root=root, train=True, download=True).data.float().div(255)
    p = data.mean(dim=0).view(-1).clamp(1e-3, 1 - 1e-3)
    out = generator.net[4]
    with torch.no_grad():
        out.bias.copy_(torch.log(p / (1 - p)).to(out.bias.device))

#function that returns a fully instantiated generator and discriminator ready for training
def build_gan(
    device=DEVICE,
    g_lr=G_LEARNING_RATE,
    d_lr=D_LEARNING_RATE,
    momentum=MOMENTUM,
    lr_gamma=LR_GAMMA,
):
    """Returns a fresh Generator, Discriminator, loss function, optimizers, and LR schedulers."""
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    init_weights(generator, discriminator)
    print("G output bias range:", generator.net[4].bias.min().item(), generator.net[4].bias.max().item())
    print("D first-layer max |w|:", discriminator.net[1].linear.weight.abs().max().item())
    criterion = nn.BCEWithLogitsLoss()
    g_opt = torch.optim.SGD(generator.parameters(), lr=g_lr, momentum=momentum)
    d_opt = torch.optim.SGD(discriminator.parameters(), lr=d_lr, momentum=momentum)

    g_scheduler = torch.optim.lr_scheduler.ExponentialLR(g_opt, gamma=lr_gamma)
    d_scheduler = torch.optim.lr_scheduler.ExponentialLR(d_opt, gamma=lr_gamma)
    return generator, discriminator, criterion, g_opt, d_opt, g_scheduler, d_scheduler


###############################################
### MNIST and Prior Distribution Processing ###
###############################################

_gmm_means_cache = {}

#for Gaussian Mixture Model
def get_gmm_means(z_dim=Z_DIM, device=DEVICE):
    """10 fixed mean vectors in z_dim-D. Per coordinate they have mean 0 and variance
    1 - GMM_COMPONENT_STD^2, so the mixture's overall per-coordinate variance is 1,
    matching the 'normal' prior and isolating the effect of multimodality."""
    key = (z_dim, str(device))
    if key not in _gmm_means_cache:
        g = torch.Generator().manual_seed(GMM_MEANS_SEED)  # CPU generator -> identical on cuda/mps/cpu
        means = torch.randn(GMM_COMPONENTS, z_dim, generator=g)
        means = (means - means.mean(dim=0)) / means.std(dim=0, unbiased=False)
        means = means * (1 - GMM_COMPONENT_STD ** 2) ** 0.5
        _gmm_means_cache[key] = means.to(device)
    return _gmm_means_cache[key]

#three different distributions of prior distribution of noise vectors
def sample_noise(batch_size, prior="uniform", z_dim=Z_DIM, device=DEVICE):
    #100-dimensional vector with each value sampled uniformly on [0, 1)
    if prior == "uniform":
        return torch.rand(batch_size, z_dim, device=device)

    #100-dimensional vector where each coordinate is sampled from standard normal distribution
    if prior == "normal":
        return torch.randn(batch_size, z_dim, device=device)

    #Gaussian Mixture Model with 10 components all summed up with each component being sampled from normal distribution, still has mean of 0
    #Gaussian Mixture Model: 10 equally weighted Gaussians N(mu_k, 0.5^2 I) in the full 100-D space
    if prior == "gmm":
        means = get_gmm_means(z_dim, device)
        component = torch.randint(0, GMM_COMPONENTS, (batch_size,), device=device)
        return means[component] + GMM_COMPONENT_STD * torch.randn(batch_size, z_dim, device=device)
    
    raise ValueError("prior must be 'uniform', 'normal', or 'gmm'")

#three different distributions of MNIST dataset 
def make_mnist_loader(sampling="uniform", batch_size=128, root="data"):
    # ToTensor converts pixels from [0, 255] to [0, 1].
    mnist = datasets.MNIST(root=root, train=True, download=True, transform=transforms.ToTensor())
    targets = mnist.targets

    #uniform distribution (perfect random sampling from entire MNIST dataset)
    if sampling == "uniform":
        return DataLoader(mnist, batch_size=batch_size, shuffle=True, drop_last=True)

    #only sampling digits 0 and 1 (to make the classification binary)
    if sampling == "digits01":
        indices = torch.where((targets == 0) | (targets == 1))[0]
        subset = Subset(mnist, indices.tolist())
        subset_targets = targets[indices]
        counts = torch.bincount(subset_targets, minlength=2).double()
        weights = 1.0 / counts[subset_targets]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        return DataLoader(subset, batch_size=batch_size, sampler=sampler, drop_last=True)

    #variable distributions of the digits
    #will only use "increasing" sampling if time allows
    if sampling == "increasing":
        # Relative sampling weights for digits 0 through 9: 1:2:...:10.
        weights = (targets + 1).double()
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        return DataLoader(mnist, batch_size=batch_size, sampler=sampler, drop_last=True)

    raise ValueError("sampling must be 'uniform', 'digits01', or 'increasing'")


############################################
### Training discriminator and generator ###
############################################

def apply_max_norm(discriminator, max_norm=D_MAX_NORM):
    """Rescales any discriminator weight vector whose norm exceeds max_norm."""
    with torch.no_grad():
        for m in discriminator.modules():
            if isinstance(m, nn.Linear):
                norms = m.weight.norm(dim=1, keepdim=True)
                m.weight.mul_((max_norm / (norms + 1e-8)).clamp(max=1.0))

def save_checkpoint(path, prior, sampling, epoch, generator, discriminator, g_opt, d_opt):
    torch.save(
        {
            "prior": prior,
            "sampling": sampling,
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "g_optimizer_state_dict": g_opt.state_dict(),
            "d_optimizer_state_dict": d_opt.state_dict(),
        },
        path,
    )

def save_sample_grid(generator, fixed_z, path, nrow=8):
    """Generates a grid of images from fixed noise and saves it as a PNG."""
    generator.eval()
    with torch.no_grad():
        # Reshape (num_samples, 784) -> (num_samples, 1, 28, 28)
        samples = generator(fixed_z).view(-1, 1, 28, 28).cpu()
    save_image(samples, path, nrow=nrow, pad_value=0.5)
    generator.train()

def train_single_trial(
    prior,
    sampling,
    num_epochs=200,
    batch_size=128,
    seed=42,
    save_dir="checkpoints",
    sample_dir="samples",
    log_interval=1,
    save_interval=1,
    sample_interval=25,
    device=None,
):
    """Instantiates and trains one GAN, saving checkpoints and periodic image grids."""
    if prior not in VALID_PRIORS:
        raise ValueError(f"prior must be one of {VALID_PRIORS}")
    if sampling not in VALID_SAMPLINGS:
        raise ValueError(f"sampling must be one of {VALID_SAMPLINGS}")

    run_device = torch.device(device) if device is not None else DEVICE

    torch.manual_seed(seed)
    os.makedirs(save_dir, exist_ok=True)

    trial_sample_dir = os.path.join(sample_dir, f"{prior}_{sampling}")
    os.makedirs(trial_sample_dir, exist_ok=True)

    generator, discriminator, criterion, g_opt, d_opt, g_scheduler, d_scheduler = build_gan(device=run_device)
    fixed_z = sample_noise(64, prior=prior, device=run_device)

    loader = make_mnist_loader(sampling=sampling, batch_size=batch_size)
    checkpoint_path = os.path.join(save_dir, f"gan_{prior}_{sampling}.pt")

    generator.train()
    discriminator.train()

    print(f"Starting training: prior='{prior}', sampling='{sampling}', epochs={num_epochs}, device={run_device}")
    completed_epoch = 0

    try:
        for epoch in range(1, num_epochs + 1):
            for real_images, _ in loader:
                curr_batch = real_images.size(0)
                real_images = real_images.view(curr_batch, -1).to(run_device)

                real_labels = torch.ones(curr_batch, device=run_device)
                fake_labels = torch.zeros(curr_batch, device=run_device)

                # 1. Train Discriminator (k = 1 step)
                d_opt.zero_grad()
                d_real_loss = criterion(discriminator(real_images), real_labels)

                z = sample_noise(curr_batch, prior=prior, device=run_device)
                fake_images = generator(z).detach()
                d_fake_loss = criterion(discriminator(fake_images), fake_labels)

                d_loss = d_real_loss + d_fake_loss
                d_loss.backward()
                d_opt.step()
                apply_max_norm(discriminator)  

                # 2. Train Generator (non-saturating max log D(G(z)) objective)
                g_opt.zero_grad()
                z = sample_noise(curr_batch, prior=prior, device=run_device)
                g_loss = criterion(discriminator(generator(z)), real_labels)
                g_loss.backward()
                g_opt.step()

            completed_epoch = epoch

            # Decay learning rate once per epoch (clamped at MIN_LR)
            if g_opt.param_groups[0]["lr"] > MIN_LR:
                g_scheduler.step()
                d_scheduler.step()
                new_momentum = min(0.7, MOMENTUM + 0.2 * (epoch / num_epochs))
                for opt in (g_opt, d_opt):
                    opt.param_groups[0]["momentum"] = new_momentum

            current_lr = g_opt.param_groups[0]["lr"]

            if epoch == 1 or epoch % log_interval == 0 or epoch == num_epochs:
                print(
                    f"[{prior} | {sampling}] Epoch {epoch}/{num_epochs} (lr={current_lr:.5f}) - "
                    f"D_loss: {d_loss.item():.4f}, G_loss: {g_loss.item():.4f}"
                )

            # Overwrite checkpoint every `save_interval` epochs
            if epoch % save_interval == 0 or epoch == num_epochs:
                save_checkpoint(
                    checkpoint_path, prior, sampling, epoch, generator, discriminator, g_opt, d_opt
                )

            # Save an 8x8 grid of generated samples every `sample_interval` epochs
            if epoch % sample_interval == 0 or epoch == num_epochs:
                img_path = os.path.join(trial_sample_dir, f"epoch_{epoch:03d}.png")
                save_sample_grid(generator, fixed_z, img_path)

    except KeyboardInterrupt:
        print(f"\nTraining interrupted at epoch {completed_epoch}. Saving current model...")
        if completed_epoch > 0:
            save_checkpoint(
                checkpoint_path, prior, sampling, completed_epoch, generator, discriminator, g_opt, d_opt
            )
            print(f"Saved checkpoint (epoch {completed_epoch}) to {checkpoint_path}")
        return generator, discriminator

    print(f"Finished {num_epochs} epochs. Saved final checkpoint to {checkpoint_path}\n")
    return generator, discriminator