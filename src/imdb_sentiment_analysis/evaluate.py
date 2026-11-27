import os
import json
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def evaluate_predictions(y_true, y_pred):

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        )
    }

    print("\nEvaluation results")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    return metrics


def predict_bilstm_loader(model, loader, device):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for reviews, labels in loader:

            reviews = reviews.to(device)

            outputs = model(reviews)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.tolist()
            )

    return all_labels, all_predictions


def predict_transformer_loader(model, loader, device):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            predictions = outputs.logits.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                batch["labels"].cpu().tolist()
            )

    return all_labels, all_predictions


def save_confusion_matrix(
    y_true,
    y_pred,
    model_name,
    save_dir="results/figures"
):

    os.makedirs(save_dir, exist_ok=True)

    matrix = confusion_matrix(
        y_true,
        y_pred
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    plt.tight_layout()

    file_path = os.path.join(
        save_dir,
        f"{model_name.lower()}_confusion_matrix.png"
    )

    plt.savefig(file_path, dpi=300)
    plt.close()

    print("Confusion matrix saved:", file_path)


def save_metrics(
    results,
    save_path="results/metrics/comparison.json"
):

    os.makedirs(
        os.path.dirname(save_path) or ".",
        exist_ok=True
    )

    with open(save_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("Metrics saved:", save_path)
