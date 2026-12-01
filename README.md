# Generative Adversarial Nets: MNIST replication

This repository contains the team's simplified PyTorch implementation of a
generative adversarial network (GAN) for MNIST handwritten digits.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If the MNIST download raises a certificate error on macOS, run the following in
the same terminal before training:

```bash
export SSL_CERT_FILE="$(python -m certifi)"
```

## Run an experiment

The baseline uses uniform latent noise and ordinary MNIST sampling:

```bash
python mnist_gan.py --z-prior uniform --data-sampling uniform --steps 3000 --save-every 500
python plot_losses.py runs/uniform_uniform
```

Each run saves its configuration, per-step losses, sample-image grids, a loss
curve, and a model checkpoint in `runs/<z-prior>_<data-sampling>/`.

Available settings:

```text
--z-prior uniform | normal | gmm
--data-sampling uniform | digits01 | increasing
```

`digits01` samples MNIST zeros and ones with equal class probability.
`increasing` samples digits with relative weights 1:2:...:10 for digits 0 to 9.

## Files

- `mnist_gan.py`: model definitions, data preparation, and training loop.
- `plot_losses.py`: generates a loss-curve figure from one run.
- `runs/`: saved outputs used as evidence in the presentation.


## Design Decision Notes
- (Generator) Switched from ReLU to Leaky ReLU activation to preserve gradients flowing back to all neurons
- (Generator) Reduced neurons per hidden layer from 1200 to 480 to reduce training time
- (Discriminator) Reduced pieces per maxout activation from 3 to 5 to reduce training time
- (Discriminator) Capped weights to prevent discriminator from overpowering generator
- Utilized different learning rates for discriminator and generator (0.2 for generator vs 0.02 for discriminator) to prevent discriminator from optimizing too fast

## Implementation Details and Results
### Model Architecture:
- Generator: 100-dimensional random noise vector input → 1200  ReLU → 1200 ReLU → 784 Sigmoid
- Discriminator: 784 vector input → Maxout(240 x 5) → Maxout(240 x 5) → 1 real/fake logit
### Notes on particular settings implemented:
- Used dropout for discriminator to reduce overfitting on the original data
- Trained discriminator for one step for each step that the generator was trained
- Trained for 200 epochs to achieve reasonable model (though more epochs may be ideal for a more precise generator)
- Used learning rate that decayed with epochs for generator and discriminator to stabilize updates toward the end of training
### Results:
- Our model showed that a normal prior produces the best generator-discriminator pair through comparing loss values and visually inspecting randomly generated images.
- Our result went against our hypothesis that a Gaussian Mixture Model prior for the random input vector into the generator would be best suitable for generating discrete classes of outputs (digits). 



## Final Presentation:
Slideshow (accessible by all): https://docs.google.com/presentation/d/1ZiIR4qy8SREH7dyKkEZDnvqvn1P4J78bgXGtpKnSL-I/edit?usp=sharing

## Citations:
### Research paper (Generative Adversarial Nets, 2014)
- Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets. In Advances in Neural Information Processing Systems (Vol. 27, pp. 2672–2680). https://drive.google.com/file/d/1ZQz4bzAORsHGmpb3znGhblyjeGDYASxE/view?usp=sharing
### Dataset used (MNIST Digits from Kaggle)
- Khodabakhsh, H. (2019). MNIST dataset [Data set]. Kaggle. https://www.kaggle.com/datasets/hojjatk/mnist-dataset. 
### AI Support:
- Anthropic. (2026). Claude [Large language model]. https://claude.ai/ 
- Google. (2026). Gemini [Large language model]. https://gemini.google.com/

## Team Member Contribution:
- Research problem, significance, and project goal – Bella L
- Detailing our training process, researching equations for updating weights, summarizing paper’s findings – Gaurav G
- Exploring GANs framework – Bella L
- Model architecture implementation – Gaurav G and Arnav T
- Model training and updates – Gaurav G
- Designing experiment – Gaurav G
- Hypotheses and testing – Bella L
- Analyzing experimental results – Gaurav G and Arnav T
- Researching future experiments and next steps – Arnav T
- Limitations and insights/findings – Gaurav G
- Documentation of modifications from original paper – Gaurav G

## AI Usage Disclosure:
- Helping with implementing the generator and discriminator neural networks, specifically for the training phase
- Helping to understand the mathematical theorems listed in the research paper
- Debugging our models and suggesting potential changes to reduce partial mode collapse issue for our generator
