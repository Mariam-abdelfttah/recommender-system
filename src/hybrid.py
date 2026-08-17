import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split as surprise_split

# ============================================
# STEP 1: Load data
# ============================================
interactions = pd.read_csv('data/interactions_clean.csv')
products = pd.read_csv('data/olist_products_dataset.csv')

interactions_sample = interactions.sample(n=20000, random_state=42)
products_unique = products.drop_duplicates(subset=['product_id']).copy()
products_unique['product_category_name'] = products_unique['product_category_name'].fillna('unknown')

sample_product_ids = interactions_sample['product_id'].unique()
products_sample = products_unique[products_unique['product_id'].isin(sample_product_ids)].reset_index(drop=True)

numeric_cols = ['product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm']
for col in numeric_cols:
    products_sample[col] = products_sample[col].fillna(products_sample[col].median())

# ============================================
# STEP 2: Build the Content-Based model
# ============================================
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(products_sample['product_category_name'])
text_similarity = cosine_similarity(tfidf_matrix)

scaler = MinMaxScaler()
numeric_scaled = scaler.fit_transform(products_sample[numeric_cols])
numeric_similarity = cosine_similarity(numeric_scaled)

content_similarity = (0.7 * text_similarity) + (0.3 * numeric_similarity)

def get_content_score(product_id_a, product_id_b):
    """Returns the similarity score between two products from the Content-Based model"""
    if product_id_a not in products_sample['product_id'].values or product_id_b not in products_sample['product_id'].values:
        return 0.0
    idx_a = products_sample[products_sample['product_id'] == product_id_a].index[0]
    idx_b = products_sample[products_sample['product_id'] == product_id_b].index[0]
    return content_similarity[idx_a][idx_b]

# ============================================
# STEP 3: Build the Collaborative Filtering model
# ============================================
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(interactions_sample[['user_id', 'product_id', 'rating']], reader)
trainset, testset = surprise_split(data, test_size=0.2, random_state=42)

cf_model = SVD(n_factors=50, random_state=42)
cf_model.fit(trainset)

def get_cf_score(user_id, product_id):
    """Returns the predicted rating from the Collaborative Filtering model, normalized to 0-1"""
    pred = cf_model.predict(user_id, product_id)
    return pred.est / 5.0

# ============================================
# STEP 4: Core hybrid recommendation function
# ============================================
def hybrid_recommend(user_id, n=5, content_weight=0.4, cf_weight=0.6):
    """
    Combines Content-Based and Collaborative Filtering scores.
    content_weight + cf_weight should sum to 1.0
    """
    user_products = interactions_sample[interactions_sample['user_id'] == user_id]['product_id'].tolist()

    if len(user_products) == 0:
        return "User has no interaction history (Cold Start)."

    last_product = user_products[-1]

    all_products = products_sample['product_id'].unique()
    scores = []

    for product_id in all_products:
        if product_id in user_products:
            continue

        content_score = get_content_score(last_product, product_id)
        cf_score = get_cf_score(user_id, product_id)

        final_score = (content_weight * content_score) + (cf_weight * cf_score)

        scores.append({
            'product_id': product_id,
            'content_score': round(content_score, 3),
            'cf_score': round(cf_score, 3),
            'final_score': round(final_score, 3)
        })

    scores_df = pd.DataFrame(scores).sort_values('final_score', ascending=False).head(n)
    return scores_df, last_product

# ============================================
# STEP 5: Explainability function
# ============================================
def explain_recommendation(row, last_product, user_id):
    """Generates a clear reason for the recommendation based on which model contributed more"""
    product_id = row['product_id']
    content_score = row['content_score']
    cf_score = row['cf_score']

    category = products_sample.loc[products_sample['product_id'] == product_id, 'product_category_name'].values
    category = category[0] if len(category) > 0 else 'unknown'

    if content_score > cf_score:
        reason = f"Because it's similar to a product ({category}) you purchased before"
    else:
        reason = "Because users similar to you rated this product highly"

    return reason

# ============================================
# STEP 6: Test the full system on a real user
# ============================================
test_user = interactions_sample['user_id'].iloc[0]

print(f"=== Hybrid Recommendations for user: {test_user} ===\n")

result = hybrid_recommend(test_user, n=5)

if isinstance(result, str):
    print(result)
else:
    recommendations, last_product = result

    for _, row in recommendations.iterrows():
        reason = explain_recommendation(row, last_product, test_user)
        print(f"Product: {row['product_id']}")
        print(f"  Final Score: {row['final_score']} (Content: {row['content_score']}, CF: {row['cf_score']})")
        print(f"  Reason: {reason}")
        print()