import os
import re
import html
import shutil
from collections import Counter

import kagglehub
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


SEED = 42

PAD_ID = 0
UNK_ID = 1


def download_imdb_dataset(destination_dir):

    os.makedirs(destination_dir, exist_ok=True)

    print("Downloading IMDB dataset...")

    dataset_path = kagglehub.dataset_download(
        "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"
    )

    csv_path = None

    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(".csv"):
                csv_path = os.path.join(root, file)
                break

        if csv_path:
            break

    if csv_path is None:
        raise FileNotFoundError("Could not find the CSV file.")

    destination = os.path.join(
        destination_dir,
        "IMDB Dataset.csv"
    )

    if os.path.abspath(csv_path) != os.path.abspath(destination):
        shutil.copy2(csv_path, destination)

    print("Dataset ready.")

    return destination


def clean_text(text):

    text = html.unescape(str(text))
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_imdb_csv(csv_path):

    df = pd.read_csv(csv_path)

    df = df[["review", "sentiment"]].copy()

    df.dropna(inplace=True)

    df["sentiment"] = (
        df["sentiment"]
        .str.lower()
        .str.strip()
    )

    df = df[
        df["sentiment"].isin(["positive", "negative"])
    ]

    df.drop_duplicates(subset="review", inplace=True)

    df["text"] = df["review"].apply(clean_text)

    df["label"] = df["sentiment"].map({
        "negative": 0,
        "positive": 1
    })

    df = df[["text", "label"]].reset_index(drop=True)

    print("Dataset loaded:", df.shape)

    return df


def split_dataset(df):

    X = df["text"].values
    y = df["label"].values

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=y_temp
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Test samples:", len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test


def tokenize(text):

    return re.findall(r"[a-z']+|[!?.,]", str(text).lower())


def build_vocab(texts, max_vocab_size=20000):

    word_counts = Counter()

    for text in texts:
        word_counts.update(tokenize(text))

    vocab = {
        "<PAD>": PAD_ID,
        "<UNK>": UNK_ID
    }

    for word, _ in word_counts.most_common(max_vocab_size - 2):
        vocab[word] = len(vocab)

    print("Vocabulary size:", len(vocab))

    return vocab


def encode_text(text, vocab, max_length=256):

    tokens = tokenize(text)

    encoded = [
        vocab.get(word, UNK_ID)
        for word in tokens[:max_length]
    ]

    encoded += [PAD_ID] * (max_length - len(encoded))

    return encoded


class LSTMReviewDataset(Dataset):

    def __init__(self, texts, labels, vocab, max_length=256):

        self.reviews = [
            encode_text(text, vocab, max_length)
            for text in texts
        ]

        self.labels = labels

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        review = torch.tensor(
            self.reviews[index],
            dtype=torch.long
        )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return review, label


def create_lstm_loaders(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    vocab,
    max_length=256,
    batch_size=128
):

    train_dataset = LSTMReviewDataset(
        X_train, y_train, vocab, max_length
    )

    val_dataset = LSTMReviewDataset(
        X_val, y_val, vocab, max_length
    )

    test_dataset = LSTMReviewDataset(
        X_test, y_test, vocab, max_length
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size
    )

    return train_loader, val_loader, test_loader


class TransformerReviewDataset(Dataset):

    def __init__(self, texts, labels, tokenizer, max_length=256):

        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )

        self.labels = labels

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item


def create_transformer_loaders(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    tokenizer,
    max_length=256,
    batch_size=16
):

    train_dataset = TransformerReviewDataset(
        X_train, y_train, tokenizer, max_length
    )

    val_dataset = TransformerReviewDataset(
        X_val, y_val, tokenizer, max_length
    )

    test_dataset = TransformerReviewDataset(
        X_test, y_test, tokenizer, max_length
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size
    )

    return train_loader, val_loader, test_loader
