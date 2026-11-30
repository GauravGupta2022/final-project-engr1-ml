import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

################################################
### Generator and Discriminator Architecture ###
################################################

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

#hyperparameters for minibatch SGD 
LEARNING_RATE = 0.01 #same as paper
MOMENTUM = 0.5 #same as paper

#dropout hyperparameters for discriminator
D_INPUT_DROPOUT = 0.2 #same as paper
D_HIDDEN_DROPOUT = 0.5 #same as paper

#model architecture constants
Z_DIM        = 100 #number dimensions for random noise vector
G_H1_NEURONS = 480 #number neurons in first hidden layer for generator
G_H2_NEURONS = 480 #number neurons in second hidden laer for generator
IMAGE_DIM    = 784 #number of pixels per image (28*28)
D_H1_NEURONS = 240 #number neurons in first hidden layer for discriminator
D_H2_NEURONS = 240 #number neurons in second hidden layer for discriminator
D_NUM_PIECES = 3 #number of pieces per maxout for discriminator

'''
Model architecture:
Generator: 100-dim random noise vector -> 480 ReLU -> 480 ReLU -> 784 Sigmoid
Discriminator: 784 -> Maxout(240 x 3) -> Maxout(240 x 3) -> 1 real/fake logit
'''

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
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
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


generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

# BCEWithLogitsLoss applies the final sigmoid internally and stably.
adversarial_loss = nn.BCEWithLogitsLoss()

#optimizers for generator and discriminator
generator_optimizer = torch.optim.SGD(generator.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
discriminator_optimizer = torch.optim.SGD(discriminator.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)


#function that returns the model architecture for other files to call
def build_gan(device=DEVICE, lr=LEARNING_RATE, momentum=MOMENTUM):
    """Returns a fresh Generator, Discriminator, loss function, and optimizers."""
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    criterion = nn.BCEWithLogitsLoss()
    g_opt = torch.optim.SGD(generator.parameters(), lr=lr, momentum=momentum)
    d_opt = torch.optim.SGD(discriminator.parameters(), lr=lr, momentum=momentum)
    return generator, discriminator, criterion, g_opt, d_opt


###############################################
### MNIST and Prior Distribution Processing ###
###############################################

#three different distributions of prior distribution of noise vectors
def sample_noise(batch_size, prior="uniform", z_dim=Z_DIM, device=DEVICE):
    #100-dimensional vector with each value sampled uniformly on [0, 1)
    if prior == "uniform":
        return torch.rand(batch_size, z_dim, device=device)

    #100-dimensional vector where each coordinate is sampled from standard normal distribution
    if prior == "normal":
        return torch.randn(batch_size, z_dim, device=device)

    #Gaussian Mixture Model with 10 components all summed up with each component being sampled from normal distribution, still has mean of 0
    #10 components chosen for GMM since there are 10 MNIST digit classes (each component is scaled down by factor of 10)
    if prior == "gmm":
        component = torch.randint(0, 10, (batch_size,), device=device)
        z = 0.5 * torch.randn(batch_size, z_dim, device=device)
        z[:, 0] += component.float() - 4.5
        return z
    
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
