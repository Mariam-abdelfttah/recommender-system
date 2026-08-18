import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

# ============================================
# STEP 1: Load data and train the model
# ============================================
interactions = pd.read_csv('data/interactions_clean.csv')
interactions_sample = interactions.sample(n=50000, random_state=42)

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(interactions_sample[['user_id', 'product_id', 'rating']], reader)
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

model = SVD(n_factors=50, random_state=42)
model.fit(trainset)
predictions = model.test(testset)

# ============================================
# STEP 2: Accuracy metrics (RMSE, MAE)
# ============================================
rmse = accuracy.rmse(predictions, verbose=False)
mae = accuracy.mae(predictions, verbose=False)

# ============================================
# STEP 3: Precision@K and Recall@K
# ============================================
def precision_recall_at_k(predictions, k=5, threshold=3.5):
    """
    Computes Precision@K and Recall@K per user, then averages across users.
    threshold: any rating above this is considered 'relevant'
    """
    user_predictions = {}
    for pred in predictions:
        user_predictions.setdefault(pred.uid, []).append((pred.est, pred.r_ui))

    precisions = []
    recalls = []

    for uid, user_ratings in user_predictions.items():
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        top_k = user_ratings[:k]

        n_relevant = sum(1 for (_, true_r) in user_ratings if true_r >= threshold)
        n_relevant_in_top_k = sum(1 for (_, true_r) in top_k if true_r >= threshold)

        precision = n_relevant_in_top_k / k if k > 0 else 0
        recall = n_relevant_in_top_k / n_relevant if n_relevant > 0 else 0

        precisions.append(precision)
        recalls.append(recall)

    return np.mean(precisions), np.mean(recalls)

precision, recall = precision_recall_at_k(predictions, k=5, threshold=3.5)

# ============================================
# STEP 4: Coverage
# ============================================
def coverage(predictions, total_products):
    recommended_products = set(pred.iid for pred in predictions)
    return len(recommended_products) / total_products

total_products = interactions_sample['product_id'].nunique()
cov = coverage(predictions, total_products)

# ============================================
# STEP 5: Final report
# ============================================
print("=" * 50)
print("           EVALUATION REPORT")
print("=" * 50)
print(f"Dataset size (sample):     {len(interactions_sample)}")
print(f"Number of users:           {interactions_sample['user_id'].nunique()}")
print(f"Number of products:       {total_products}")
print("-" * 50)
print(f"RMSE:                      {rmse:.4f}")
print(f"MAE:                       {mae:.4f}")
print(f"Precision@5:               {precision:.4f}")
print(f"Recall@5:                  {recall:.4f}")
print(f"Coverage:                  {cov:.4f}  ({cov*100:.1f}% of products)")
print("=" * 50) 