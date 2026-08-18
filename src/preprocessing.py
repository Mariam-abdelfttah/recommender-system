import pandas as pd

# ============================================
# STEP 1: Load raw datasets
# ============================================
customers = pd.read_csv('data/olist_customers_dataset.csv')
products = pd.read_csv('data/olist_products_dataset.csv')
orders = pd.read_csv('data/olist_orders_dataset.csv')
order_items = pd.read_csv('data/olist_order_items_dataset.csv')
reviews = pd.read_csv('data/olist_order_reviews_dataset.csv')
category_translation = pd.read_csv('data/product_category_name_translation.csv')

# ============================================
# STEP 2: Translate category names to English
# ============================================
products = products.merge(category_translation, on='product_category_name', how='left')
products['product_category_name_english'] = products['product_category_name_english'].fillna('unknown')

# Build a readable product label: "Category Name #shortid"
products['product_label'] = (
    products['product_category_name_english'].str.replace('_', ' ').str.title()
    + ' #' + products['product_id'].str[:6]
)

# Save a lookup table other scripts can use to display readable names
products_named = products[['product_id', 'product_category_name_english', 'product_label']].copy()
products_named.to_csv('data/products_named.csv', index=False)
print("Saved product name lookup to data/products_named.csv")

# ============================================
# STEP 3: Merge everything into one master table
# ============================================
orders_merged = order_items.merge(
    orders[['order_id', 'customer_id', 'order_status']],
    on='order_id',
    how='left'
)

orders_merged = orders_merged.merge(
    reviews[['order_id', 'review_score']],
    on='order_id',
    how='left'
)

orders_merged = orders_merged.merge(
    products[['product_id', 'product_category_name', 'product_category_name_english', 'product_label']],
    on='product_id',
    how='left'
)

orders_merged = orders_merged.merge(
    customers[['customer_id', 'customer_unique_id', 'customer_state']],
    on='customer_id',
    how='left'
)

# ============================================
# STEP 4: Build the final interactions table
# ============================================
interactions = orders_merged[[
    'customer_unique_id',
    'product_id',
    'product_label',
    'product_category_name_english',
    'price',
    'review_score',
    'order_status'
]].copy()

interactions = interactions.rename(columns={
    'customer_unique_id': 'user_id',
    'review_score': 'rating'
})

# ============================================
# STEP 5: Basic cleaning
# ============================================
interactions_clean = interactions.dropna(subset=['rating']).copy()
interactions_clean['rating'] = interactions_clean['rating'].astype(int)
interactions_clean = interactions_clean[interactions_clean['order_status'] != 'canceled']

print("=== Final Interactions Table ===")
print(interactions_clean[['user_id', 'product_label', 'rating']].head(10))
print("\nShape:", interactions_clean.shape)
print("\nUnique users:", interactions_clean['user_id'].nunique())
print("Unique products:", interactions_clean['product_id'].nunique())
print("\nRating distribution:")
print(interactions_clean['rating'].value_counts().sort_index())

# ============================================
# STEP 6: Save the final table
# ============================================
interactions_clean.to_csv('data/interactions_clean.csv', index=False)
print("\nSaved to data/interactions_clean.csv")