# IMDB Movie Review Sentiment Analysis

A Deep Learning project that compares two approaches for classifying movie reviews as **Positive** or **Negative** using Natural Language Processing (NLP).

The project uses the **IMDB Dataset of 50K Movie Reviews** and compares a custom BiLSTM model built with PyTorch against a fine-tuned DistilBERT model.

## Project Overview

Sentiment analysis is an NLP task that aims to identify the emotional polarity of a text.

In this project, I implemented and compared two deep learning approaches:

- **BiLSTM:** A bidirectional recurrent neural network built from scratch using PyTorch. It learns word representations through an embedding layer and captures contextual information in both directions.
- **DistilBERT:** A pretrained Transformer model (`distilbert-base-uncased`) fine-tuned on the IMDB dataset for binary sentiment classification.

Both models use the same training, validation, and test split to ensure a fair comparison.

## Dataset

**IMDB Dataset of 50K Movie Reviews**

- Source: [Kaggle – IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- Total reviews: 50,000
- Classes: Positive and Negative
- Input: Movie review text
- Target: Sentiment label
- Download: KaggleHub

### Data Split

The dataset was divided using stratified sampling.

| Subset | Samples | Percentage |
|---|---:|---:|
| Training | 39,665 | 79.33% |
| Validation | 4,958 | 9.92% |
| Testing | 4,959 | 9.92% |
| **Total** | **49,582** | **99.16%** |

*Note: The sample counts represent the actual split used during the experiment.*

## Models

### 1. BiLSTM

The first model was developed from scratch using PyTorch.

Architecture:

1. Text tokenization
2. Vocabulary construction
3. Embedding layer
4. Bidirectional LSTM
5. Dropout
6. Fully connected classification layer

The model uses padding and unknown-word tokens to handle reviews with different lengths.

### 2. DistilBERT

The second model is based on the pretrained `distilbert-base-uncased` architecture.

It was fine-tuned on the IMDB training dataset using the Hugging Face Transformers library, with a classification head for two sentiment classes.

## Experimental Setup

| Configuration | Value |
|---|---|
| Dataset | IMDB Dataset of 50K Movie Reviews |
| Training samples | 39,665 |
| Validation samples | 4,958 |
| Test samples | 4,959 |
| Device | CUDA (GPU) |
| Framework | PyTorch |
| Evaluation | Accuracy, Precision, Recall, F1-score |

## Results

Both models were evaluated on the same test set.

### Performance Comparison

| Metric | BiLSTM | DistilBERT |
|---|---:|---:|
| Accuracy | 86.59% | **90.52%** |
| Precision | 86.10% | **94.06%** |
| Recall | **87.38%** | 86.58% |
| F1-score | 86.74% | **90.17%** |

### Training Time

| Model | Training Time |
|---|---:|
| BiLSTM | 55.07 seconds |
| DistilBERT | 1,868.23 seconds |
 
### Key Findings

- DistilBERT achieved the best overall performance, with 90.52% accuracy and a 90.17% F1-score.
- DistilBERT achieved higher precision than BiLSTM.
- BiLSTM obtained slightly higher recall.
- BiLSTM was significantly faster to train, taking approximately 55 seconds compared to 31 minutes for DistilBERT.
- The experiment highlights the trade-off between computational efficiency and predictive performance.

## Project Structure

```text
imdb-sentiment-analysis/
│
├── data/
│   └── raw/
│
├── notebooks/
│   └── sentiment_analysis.ipynb
│
├── models/
│   ├── bilstm.pt
│   └── distilbert/
│
├── results/
│   ├── figures/
│   └── metrics/
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── bilstm.py
│   ├── distilbert.py
│   └── evaluate.py
│
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Technologies

- Python 3.12
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- KaggleHub
- uv
- Google Colab (GPU)

## Installation

Clone the repository:

```bash
git clone https://github.com/naibimohmed/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
```

Install Python 3.12 and create a virtual environment:

```bash
uv python install 3.12
uv venv --python 3.12
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Install project dependencies:

```bash
uv sync --extra cpu
```

If KaggleHub is not already included in the project dependencies:

```bash
uv add kagglehub
```

For GPU training, use Google Colab with a GPU runtime and install the appropriate CUDA-enabled PyTorch dependencies.

## Usage

The project follows these main steps:

1. Download the IMDB dataset using KaggleHub.
2. Load and clean the movie reviews.
3. Split the dataset into training, validation, and testing sets.
4. Build the vocabulary and prepare BiLSTM data loaders.
5. Train the BiLSTM model.
6. Fine-tune DistilBERT.
7. Evaluate both models on the test set.
8. Save evaluation metrics, classification reports, and visualizations.

Training is performed using Google Colab with GPU acceleration, especially for DistilBERT.

## Future Improvements

- Add training and validation learning curves.
- Experiment with different sequence lengths and batch sizes.
- Compare additional pretrained Transformer models.
- Build a web interface using Streamlit or FastAPI.
- Allow users to enter custom movie reviews and predict their sentiment.

## Author

**Mohamed Naibi**

- GitHub: [@naibimohmed](https://github.com/naibimohmed)
- LinkedIn: [Mohamed Naibi](https://www.linkedin.com/in/mohamed-naibi-979664352/)
- Email: [naibi5555@gmail.com](mailto:naibi5555@gmail.com)

---

*This project was developed as a practical learning exercise in Natural Language Processing and Deep Learning, focusing on comparing recurrent neural networks with pretrained Transformer architectures.*