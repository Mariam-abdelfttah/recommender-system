# E-Commerce Recommender System

An intelligent, hybrid product recommender system built for an e-commerce platform, combining Content-Based Filtering and Collaborative Filtering, with built-in explainability and multi-metric evaluation.

## Overview

This project simulates how real-world e-commerce platforms generate personalized product recommendations. It is built on the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and implements:

- **Content-Based Filtering** — recommends products similar to ones a user previously interacted with, based on category and physical attributes (TF-IDF + Cosine Similarity).
- **Collaborative Filtering** — recommends products based on patterns across similar users, using Matrix Factorization (SVD).
- **Hybrid Model** — combines both approaches with a weighted scoring system to mitigate each model's weaknesses (cold start, overspecialization).
- **Explainability** — every recommendation comes with a human-readable reason.
- **Evaluation** — measured using RMSE, MAE, Precision@K, Recall@K, and Coverage.

## Project Structure

```text
recommender_system/
├── data/                      # Dataset CSVs (not included, see setup below)
├── src/
│   ├── preprocessing.py       # Data cleaning and merging
│   ├── content_based.py       # Content-Based Filtering model
│   ├── collaborative.py       # Collaborative Filtering model (SVD)
│   ├── hybrid.py              # Hybrid model + explainability
│   └── evaluation.py          # Evaluation metrics report
├── requirements.txt
└── README.md
```

## Setup

1. Clone the repository:

```bash
git clone https://github.com/Mariam-abdelfttah/recommender-system.git
cd recommender-system
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate      # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Download the dataset:
   - Download the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle
   - Extract and place all CSV files into the `data/` folder

## Usage

Run the scripts in order:

```bash
python src/preprocessing.py     # Step 1: Clean and merge raw data
python src/content_based.py     # Step 2: Test content-based recommendations
python src/collaborative.py     # Step 3: Test collaborative filtering
python src/hybrid.py            # Step 4: Test hybrid recommendations with explanations
python src/evaluation.py        # Step 5: Generate full evaluation report
```

## Evaluation Results (on a 20k-interaction sample)

| Metric | Value |
|---|---|
| RMSE | 1.3565 |
| MAE | 1.0832 |
| Precision@5 | 0.1525 |
| Recall@5 | 0.7566 |
| Coverage | 28.4% |

## Key Design Decisions

- **`customer_unique_id`** is used as the user identifier instead of `customer_id`, since Olist assigns a new `customer_id` per order even for the same person.
- **Hybrid weighting** is set to 40% content-based / 60% collaborative filtering by default, adjustable via function parameters.
- **Sparsity** is a known limitation: most users in the dataset have only 1-2 interactions, which affects prediction accuracy. This reflects realistic e-commerce behavior rather than a modeling flaw.

## Author

Mariam Abdelfattah — AIE425, Intelligent Recommender Systems