from gan_experiment import train_single_trial

def main():
    train_single_trial(
        prior="gmm",           # Options: "uniform", "normal", "gmm"
        sampling="increasing", # Options: "uniform", "digits01", "increasing"
        num_epochs=150,
        batch_size=128,
        seed=42,
        save_dir="checkpoints",
    )

if __name__ == "__main__":
    main()