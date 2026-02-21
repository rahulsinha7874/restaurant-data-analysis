import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# =============================================================================
# Load dataset (LOAD ONLY ONCE)
# =============================================================================
df = pd.read_csv(r"C:\Users\rahul\OneDrive\Desktop\data_analysis\Dataset.csv")

print(df.head())

# =====================================================
# LEVEL 1
# =====================================================

# TASK 1 - Top Cuisines
cuisines = df['Cuisines'].dropna().str.split(', ')
all_cuisines = [c for sub in cuisines for c in sub]
top3 = Counter(all_cuisines).most_common(3)
print("\nTop 3 Cuisines:", top3)

# TASK 2 - City Analysis
print("\nCity with most restaurants:", df['City'].value_counts().idxmax())
print("Highest avg rating city:",
      df.groupby('City')['Aggregate rating'].mean().idxmax())

# TASK 3 - Price Range
price_counts = df['Price range'].value_counts()
print("\nPrice Range Distribution:\n", price_counts)
price_counts.plot(kind='bar')
plt.title("Price Range Distribution")
plt.show()

# TASK 4 - Online Delivery
delivery_percent = (df['Has Online delivery'] == 'Yes').mean() * 100
print("\nOnline delivery %:", delivery_percent)
print("Avg rating WITH delivery:",
      df[df['Has Online delivery']=='Yes']['Aggregate rating'].mean())
print("Avg rating WITHOUT delivery:",
      df[df['Has Online delivery']=='No']['Aggregate rating'].mean())

print("\n===== LEVEL 1 COMPLETE =====")

# =====================================================
# LEVEL 2
# =====================================================

# TASK 1 - Ratings Distribution
df['Aggregate rating'].hist(bins=10)
plt.title("Rating Distribution")
plt.show()

rating_bins = pd.cut(df['Aggregate rating'], bins=[0,1,2,3,4,5])
print("\nRating ranges:\n", rating_bins.value_counts())

print("Average votes:", df['Votes'].mean())

# TASK 2 - Cuisine Combination
combo_counts = df['Cuisines'].value_counts().head(10)
print("\nTop Cuisine Combos:\n", combo_counts)

combo_ratings = df.groupby('Cuisines')['Aggregate rating'].mean().sort_values(ascending=False)
print("\nBest Rated Combos:\n", combo_ratings.head(10))

# TASK 3 - Geographic Map
plt.figure(figsize=(8,6))
plt.scatter(df['Longitude'], df['Latitude'], alpha=0.3)
plt.title("Restaurant Locations")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()

# TASK 4 - Restaurant Chains
chain_counts = df['Restaurant Name'].value_counts()
chains = chain_counts[chain_counts > 1]

print("\nTop Chains:\n", chains.head(10))

chain_name = chains.index[0]
chain_data = df[df['Restaurant Name'] == chain_name]

print("\nChain Analysis:", chain_name)
print("Avg Rating:", chain_data['Aggregate rating'].mean())
print("Avg Votes:", chain_data['Votes'].mean())

print("\n===== LEVEL 2 COMPLETE =====")

# =====================================================
# LEVEL 3 START
# =====================================================
print("\n========== LEVEL 3 ==========")

# -----------------------------------------------------
# TASK 1 — Reviews Analysis (NLP)
# -----------------------------------------------------
print("\n--- Reviews Analysis ---")

if 'Reviews' in df.columns:

    # Fill missing
    df['Reviews'] = df['Reviews'].fillna("")

    # Clean text
    df['clean_reviews'] = df['Reviews'].str.lower().str.replace(r'[^a-z\s]', '', regex=True)

    # Word frequency
    from collections import Counter
    words = " ".join(df['clean_reviews']).split()
    print("Top 20 words:")
    print(Counter(words).most_common(20))

    # Review length
    df['review_length'] = df['clean_reviews'].apply(len)

    # Graph
    plt.figure(figsize=(6,4))
    plt.scatter(df['review_length'], df['Aggregate rating'], alpha=0.3)
    plt.title("Review Length vs Rating")
    plt.xlabel("Review Length")
    plt.ylabel("Rating")
    plt.show()

    # Correlation
    corr = df['review_length'].corr(df['Aggregate rating'])
    print("Correlation:", corr)

else:
    print("No Reviews column found (Skipping NLP)")

# -----------------------------------------------------
# TASK 2 — Votes Analysis
# -----------------------------------------------------
print("\n--- Votes Analysis ---")

# Top voted restaurants
top_votes = df.sort_values(by='Votes', ascending=False).head(10)
print("Top 10 most voted restaurants:")
print(top_votes[['Restaurant Name', 'Votes', 'Aggregate rating']])

# Scatter plot
plt.figure(figsize=(6,4))
plt.scatter(df['Votes'], df['Aggregate rating'], alpha=0.3)
plt.title("Votes vs Rating")
plt.xlabel("Votes")
plt.ylabel("Rating")
plt.show()

# Correlation
vote_corr = df['Votes'].corr(df['Aggregate rating'])
print("Votes-Rating Correlation:", vote_corr)

# -----------------------------------------------------
# TASK 3 — Price vs Services
# -----------------------------------------------------
print("\n--- Price vs Services ---")

if 'Has Online delivery' in df.columns and 'Has Table booking' in df.columns:

    df['OnlineDelivery'] = df['Has Online delivery'].map({'Yes':1, 'No':0})
    df['TableBooking'] = df['Has Table booking'].map({'Yes':1, 'No':0})

    service_analysis = df.groupby('Price range')[['OnlineDelivery','TableBooking']].mean()
    print(service_analysis)

    # Bar chart
    service_analysis.plot(kind='bar')
    plt.title("Price Range vs Services")
    plt.ylabel("Availability Ratio")
    plt.show()

else:
    print("Required service columns not found")

print("\n===== LEVEL 3 COMPLETE =====")


