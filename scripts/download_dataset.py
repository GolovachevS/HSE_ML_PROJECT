from datasets import load_dataset
import pandas as pd
import os

def download_dataset():
    print("Downloading dataset from HuggingFace...")

    dataset = load_dataset(
        "purulalwani/Synthetic-Financial-Datasets-For-Fraud-Detection",
        split="train"
    )

    df = dataset.to_pandas()

    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/transactions.csv", index=False)

    print("Dataset saved to data/raw/transactions.csv")
    print(f"Shape: {df.shape}")

if __name__ == "__main__":
    download_dataset()
