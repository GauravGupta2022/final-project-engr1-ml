from gan_experiment import train_single_trial

PRIOR = "uniform" # Options: "uniform", "normal", "gmm"
MNIST_SAMPLING = "uniform" # Options: "uniform", "digits01", "increasing"

def main():
    train_single_trial(
        prior=PRIOR,           
        sampling=MNIST_SAMPLING, 
        num_epochs=200,
        batch_size=128,
        seed=42,
        save_dir="checkpoints",
    )

if __name__ == "__main__":
    main()