import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = "distilbert-base-uncased"


def load_distilbert():

    print("Loading DistilBERT...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    return tokenizer, model


def run_epoch(model, loader, device, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0
    correct = 0
    total = 0

    for batch in loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(**batch)

            loss = outputs.loss

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

        predictions = outputs.logits.argmax(dim=1)
        labels = batch["labels"]

        total_loss += loss.item() * labels.size(0)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


def train_distilbert(
    model,
    train_loader,
    val_loader,
    device,
    epochs=2,
    learning_rate=2e-5,
    save_path="models/distilbert"
):

    model = model.to(device)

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

    for epoch in range(epochs):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            device,
            optimizer
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)

        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Train loss: {train_loss:.4f} | Train accuracy: {train_acc:.4f}")
        print(f"Val loss:   {val_loss:.4f} | Val accuracy:   {val_acc:.4f}")

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            os.makedirs(save_path, exist_ok=True)

            model.save_pretrained(save_path)

            print("Best DistilBERT model saved.")
    model = AutoModelForSequenceClassification.from_pretrained(
        save_path
    )

    model.to(device)
    model.eval()
    return model, history


def load_finetuned_distilbert(model_path, device):

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )

    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    return tokenizer, model


def predict_distilbert(
    model,
    tokenizer,
    text,
    device,
    max_length=256
):

    model.eval()

    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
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
