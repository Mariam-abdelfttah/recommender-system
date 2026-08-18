import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

# ============================================
# STEP 1: Load interactions data (already has product_label)
# ============================================
interactions = pd.read_csv('data/interactions_clean.csv')
interactions_sample = interactions.sample(n=20000, random_state=42)

# Lookup table: product_id -> product_label (for display only)
product_labels = interactions_sample.drop_duplicates(subset=['product_id']).set_index('product_id')['product_label']

print("Sample shape:", interactions_sample.shape)
print(interactions_sample[['user_id', 'product_label', 'rating']].head())

# ============================================
# STEP 2: Prepare data for the Surprise library
# ============================================
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(
    interactions_sample[['user_id', 'product_id', 'rating']],
    reader
)

# ============================================
# STEP 3: Train/test split
# ============================================
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

# ============================================
# STEP 4: Train SVD model (Matrix Factorization)
# ============================================
model = SVD(n_factors=50, random_state=42)
model.fit(trainset)

# ============================================
# STEP 5: Evaluate on test set
# ============================================
predictions = model.test(testset)

rmse = accuracy.rmse(predictions)
mae = accuracy.mae(predictions)

print(f"\nRMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")

# ============================================
# STEP 6: Function to recommend products for a user (returns readable labels)
# ============================================
def recommend_products(user_id, n=5):
    all_products = interactions_sample['product_id'].unique()
    user_products = interactions_sample[interactions_sample['user_id'] == user_id]['product_id'].tolist()

    predictions_list = []
    for product_id in all_products:
        if product_id not in user_products:
            pred = model.predict(user_id, product_id)
            predictions_list.append((product_id, pred.est))

    predictions_list.sort(key=lambda x: x[1], reverse=True)

    return predictions_list[:n]

# ============================================
# STEP 7: Test on a real user
# ============================================
test_user = interactions_sample['user_id'].iloc[0]
print(f"\n=== Recommendations for user: {test_user} ===")

recommendations = recommend_products(test_user, n=5)
for product_id, predicted_rating in recommendations:
    label = product_labels.get(product_id, product_id)
    print(f"Product: {label} | Predicted rating: {predicted_rating:.2f}")