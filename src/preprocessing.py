import pandas as pd

# ============================================
# STEP 1: Load raw datasets
# ============================================
customers = pd.read_csv('data/olist_customers_dataset.csv')
products = pd.read_csv('data/olist_products_dataset.csv')
orders = pd.read_csv('data/olist_orders_dataset.csv')
order_items = pd.read_csv('data/olist_order_items_dataset.csv')
reviews = pd.read_csv('data/olist_order_reviews_dataset.csv')

print("=== Customers ===")
print(customers.head())
print(customers.shape)

print("\n=== Products ===")
print(products.head())
print(products.shape)

print("\n=== Orders ===")
print(orders.head())
print(orders.shape)

print("\n=== Order Items ===")
print(order_items.head())
print(order_items.shape)

print("\n=== Reviews ===")
print(reviews.head())
print(reviews.shape)

# ============================================
# STEP 2: Merge everything into one master table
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
    products[['product_id', 'product_category_name']],
    on='product_id',
    how='left'
)

orders_merged = orders_merged.merge(
    customers[['customer_id', 'customer_unique_id', 'customer_state']],
    on='customer_id',
    how='left'
)

# ============================================
# STEP 3: Build the final interactions table
# ============================================
interactions = orders_merged[[
    'customer_unique_id',
    'product_id',
    'product_category_name',
    'price',
    'review_score',
    'order_status'
]].copy()

interactions = interactions.rename(columns={
    'customer_unique_id': 'user_id',
    'review_score': 'rating'
})

# ============================================
# STEP 4: Basic cleaning
# ============================================
interactions_clean = interactions.dropna(subset=['rating']).copy()
interactions_clean['rating'] = interactions_clean['rating'].astype(int)
interactions_clean = interactions_clean[interactions_clean['order_status'] != 'canceled']

print("=== Final Interactions Table ===")
print(interactions_clean.head(10))
print("\nShape:", interactions_clean.shape)
print("\nUnique users:", interactions_clean['user_id'].nunique())
print("Unique products:", interactions_clean['product_id'].nunique())
print("\nRating distribution:")
print(interactions_clean['rating'].value_counts().sort_index())

# ============================================
# STEP 5: Save the final table for later use
# ============================================
interactions_clean.to_csv('data/interactions_clean.csv', index=False)
print("\nSaved to data/interactions_clean.csv")