import pandas as pd
from content_based import get_similar_products, products_sample as cb_products_sample
from collaborative import recommend_products, product_labels as cf_product_labels
from hybrid import hybrid_recommend, explain_recommendation, product_labels as hybrid_product_labels

# ============================================
# Helper: show a readable list of sample users/products to pick from
# ============================================
def show_sample_users(n=5):
    interactions = pd.read_csv('data/interactions_clean.csv')
    sample_users = interactions['user_id'].drop_duplicates().sample(n=n, random_state=1).tolist()
    print("\nSample user_ids you can try:")
    for u in sample_users:
        print(f"  {u}")
    return sample_users

def show_sample_products(n=5):
    products_named = pd.read_csv('data/products_named.csv')
    sample = products_named.sample(n=n, random_state=1)
    print("\nSample products you can try:")
    for _, row in sample.iterrows():
        print(f"  {row['product_id']}  ->  {row['product_label']}")
    return sample

# ============================================
# Option 1: Content-Based
# ============================================
def run_content_based():
    show_sample_products()
    product_id = input("\nEnter a product_id from the list above: ").strip()
    top_n = input("How many similar products do you want? (default 5): ").strip()
    top_n = int(top_n) if top_n else 5

    result = get_similar_products(product_id, top_n=top_n)
    print("\n=== Content-Based Recommendations ===")
    print(result)

# ============================================
# Option 2: Collaborative Filtering
# ============================================
def run_collaborative():
    show_sample_users()
    user_id = input("\nEnter a user_id from the list above: ").strip()
    n = input("How many recommendations do you want? (default 5): ").strip()
    n = int(n) if n else 5

    recommendations = recommend_products(user_id, n=n)
    print(f"\n=== Collaborative Filtering Recommendations for {user_id} ===")
    for product_id, predicted_rating in recommendations:
        label = cf_product_labels.get(product_id, product_id)
        print(f"Product: {label} | Predicted rating: {predicted_rating:.2f}")

# ============================================
# Option 3: Hybrid
# ============================================
def run_hybrid():
    show_sample_users()
    user_id = input("\nEnter a user_id from the list above: ").strip()
    n = input("How many recommendations do you want? (default 5): ").strip()
    n = int(n) if n else 5

    content_weight_input = input("Content weight (0-1, default 0.4): ").strip()
    content_weight = float(content_weight_input) if content_weight_input else 0.4
    cf_weight = 1 - content_weight

    result = hybrid_recommend(user_id, n=n, content_weight=content_weight, cf_weight=cf_weight)

    print(f"\n=== Hybrid Recommendations for {user_id} ===\n")
    if isinstance(result, str):
        print(result)
    else:
        recommendations, last_product = result
        for _, row in recommendations.iterrows():
            label = hybrid_product_labels.get(row['product_id'], row['product_id'])
            reason = explain_recommendation(row, last_product, user_id)
            print(f"Product: {label}")
            print(f"  Final Score: {row['final_score']} (Content: {row['content_score']}, CF: {row['cf_score']})")
            print(f"  Reason: {reason}")
            print()

# ============================================
# Option 4: Full Evaluation Report
# ============================================
def run_evaluation():
    import evaluation  # running this module directly prints the full report
    print("\n(See evaluation report above)")

# ============================================
# Main Menu
# ============================================
def main_menu():
    while True:
        print("\n" + "=" * 50)
        print("      E-COMMERCE RECOMMENDER SYSTEM")
        print("=" * 50)
        print("1. Content-Based Recommendations")
        print("2. Collaborative Filtering Recommendations")
        print("3. Hybrid Recommendations (with explanations)")
        print("4. Run Full Evaluation Report")
        print("5. Exit")

        choice = input("\nChoose an option (1-5): ").strip()

        if choice == '1':
            run_content_based()
        elif choice == '2':
            run_collaborative()
        elif choice == '3':
            run_hybrid()
        elif choice == '4':
            run_evaluation()
        elif choice == '5':
            print("Goodbye!")
            break
        else:
            print("Invalid choice, please enter a number from 1 to 5.")

if __name__ == "__main__":
    main_menu()