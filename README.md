# Generative Adversarial Nets: MNIST Replication

This repository contains our team's simplified PyTorch implementation of a
generative adversarial network (GAN) trained on handwritten digits from the MNIST dataset.

## Details:
- UCLA, Fall 2026
- Course: Engineering 1: Machine Learning
- Team members: Gaurav Gupta, Bella Liu, Arnav Tiwari

## Files
- `gan_experiment.py`: model architecture, data preparation functions, training loop
- `train_model.py`: file with main function for training the model based on argument for type of prior distribution (this is the file you run to train a model)
- `final_image_samples/`: saved sample images generated every 25 epochs during training for each trial
- `final_saved_models/`: saved model parameters for generator-discriminator pair for each trial (.pt files)

## Setup for Replication
- Fork this repository, and clone it to your IDE
- Download all the relevant Python libraries if needed (listed in import statements in `gan_experiment.py` file)
- Change the constants for the prior distribution and MNIST sampling distribution in the `train_model.py`
- Available settings for `train_model.py`: PRIOR: ["uniform", "normal", "gmm"]; MNIST_SAMPLING: ["uniform", "digits01", "increasing"]
- Run `train_model.py` using the command `python3 train_model.py` in Terminal on a Mac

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
