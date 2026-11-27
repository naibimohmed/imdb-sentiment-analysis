import os
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from src.data import encode_text


class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        dropout=0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            hidden_dim * 2,
            2
        )

    def forward(self, reviews):

        # Count the real words in each review.
        lengths = (reviews != 0).sum(dim=1)

        # Avoid having a sequence with length zero.
        lengths = lengths.clamp(min=1).cpu()

        embedded = self.embedding(reviews)

        packed_reviews = pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed_reviews)

        # Get the last hidden state from both directions.
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.classifier(combined)


def run_epoch(model, loader, criterion, device, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0
    correct = 0
    total = 0

    for reviews, labels in loader:

        reviews = reviews.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(reviews)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()

                # Prevent very large gradients.
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


def train_bilstm(
    model,
    train_loader,
    val_loader,
    device,
    epochs=5,
    learning_rate=0.001,
    save_path="models/bilstm.pt"
):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    best_val_loss = float("inf")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    for epoch in range(epochs):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)

        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Train loss: {train_loss:.4f} | Train accuracy: {train_acc:.4f}")
        print(f"Val loss:   {val_loss:.4f} | Val accuracy:   {val_acc:.4f}")

        # Save the model when validation loss improves.
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                save_path
            )

            print("Best model saved.")
    model.load_state_dict(
        torch.load(save_path, map_location=device)
    )

    model.eval()
    return model, history


def load_bilstm(model, model_path, device):

    model.load_state_dict(
        torch.load(model_path, map_location=device)
    )

    model.to(device)
    model.eval()

    return model


def predict_bilstm(model, text, vocab, device, max_length=256):

    model.eval()

    encoded = encode_text(
        text,
        vocab,
        max_length
    )

    review = torch.tensor(
        [encoded],
        dtype=torch.long
    ).to(device)

    with torch.no_grad():

        outputs = model(review)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    predicted_label = probabilities.argmax(dim=1).item()

    sentiment = "positive" if predicted_label == 1 else "negative"

    confidence = probabilities[0][predicted_label].item()

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "probabilities": {
            "negative": probabilities[0][0].item(),
            "positive": probabilities[0][1].item()
        }
    }
