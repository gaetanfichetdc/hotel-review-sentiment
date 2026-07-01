import pandas as pd

df = pd.read_csv("data/Hotel_Reviews.csv")
print(f"Total rows: {len(df)}")
print(f"\nScore distribution:")
print(df["Reviewer_Score"].describe())

# Each row has a Negative_Review and Positive_Review
# We'll split them into individual reviews with labels
# "No Negative" and "No Positive" are placeholders for empty reviews

neg = df[["Negative_Review"]].copy()
neg.columns = ["text"]
neg["label"] = 0
neg = neg[neg["text"].str.strip() != "No Negative"]

pos = df[["Positive_Review"]].copy()
pos.columns = ["text"]
pos["label"] = 1
pos = pos[pos["text"].str.strip() != "No Positive"]

reviews = pd.concat([neg, pos], ignore_index=True)
reviews["text"] = reviews["text"].str.strip()
reviews = reviews[reviews["text"].str.len() > 20]

print(f"\nAfter reshaping:")
print(f"  Total reviews: {len(reviews)}")
print(f"  Positive: {(reviews['label'] == 1).sum()}")
print(f"  Negative: {(reviews['label'] == 0).sum()}")
print(f"  Ratio: {(reviews['label'] == 1).mean():.1%} positive")

print("\n--- Negative example ---")
print(reviews[reviews["label"] == 0]["text"].iloc[0][:200])
print("\n--- Positive example ---")
print(reviews[reviews["label"] == 1]["text"].iloc[0][:200])
