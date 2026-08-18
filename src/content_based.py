import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# ============================================
# STEP 1: Load data
# ============================================
products = pd.read_csv('data/olist_products_dataset.csv')
products_named = pd.read_csv('data/products_named.csv')  # has product_label

products_unique = products.drop_duplicates(subset=['product_id']).copy()
products_unique['product_category_name'] = products_unique['product_category_name'].fillna('unknown')
products_unique = products_unique.merge(products_named, on='product_id', how='left')

# ============================================
# STEP 2: Sample for faster experimentation
# ============================================
sample_size = 2000
products_sample = products_unique.sample(n=sample_size, random_state=42).reset_index(drop=True)

# ============================================
# STEP 3: Handle missing numeric values
# ============================================
numeric_cols = ['product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm']
for col in numeric_cols:
    products_sample[col] = products_sample[col].fillna(products_sample[col].median())

# ============================================
# STEP 4: Text similarity (based on category)
# ============================================
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(products_sample['product_category_name'])
text_similarity = cosine_similarity(tfidf_matrix)

# ============================================
# STEP 5: Numeric similarity (based on dimensions/weight)
# ============================================
scaler = MinMaxScaler()
numeric_scaled = scaler.fit_transform(products_sample[numeric_cols])
numeric_similarity = cosine_similarity(numeric_scaled)

# ============================================
# STEP 6: Combine into final similarity matrix
# ============================================
final_similarity = (0.7 * text_similarity) + (0.3 * numeric_similarity)

print("Final similarity matrix shape:", final_similarity.shape)

# ============================================
# STEP 7: Function to get similar products (returns readable labels)
# ============================================
def get_similar_products(product_id, top_n=5):
    if product_id not in products_sample['product_id'].values:
        return f"Product {product_id} not found in sample."

    idx = products_sample[products_sample['product_id'] == product_id].index[0]

    sim_scores = list(enumerate(final_similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]

    similar_indices = [i[0] for i in sim_scores]
    similar_products = products_sample.iloc[similar_indices][['product_label', 'product_category_name_english']].copy()
    similar_products['similarity_score'] = [round(s[1], 3) for s in sim_scores]

    return similar_products

# ============================================
# STEP 8: Test
# ============================================
test_product_id = products_sample['product_id'].iloc[0]
test_label = products_sample['product_label'].iloc[0]

print(f"\n=== Testing with Product: {test_label} ===")
print("\nTop 5 similar products:")
print(get_similar_products(test_product_id, top_n=5))