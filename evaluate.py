import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- Recreate the same data & splits ---
df = pd.read_csv("data/Hotel_Reviews.csv")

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

neg_sample = reviews[reviews["label"] == 0].sample(50000, random_state=42)
pos_sample = reviews[reviews["label"] == 1].sample(50000, random_state=42)
reviews = pd.concat([neg_sample, pos_sample]).sample(frac=1, random_state=42)

texts = reviews["text"].values
labels = reviews["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# --- Tokenize ---
VOCAB_SIZE = 15000
MAX_LEN = 150

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN)

# --- Predict ---
model = load_model("model.keras")
y_prob = model.predict(X_test_seq).flatten()
y_pred = (y_prob >= 0.5).astype(int)

# --- Metrics ---
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

cm = confusion_matrix(y_test, y_pred)
print(f"Confusion Matrix:")
print(f"  TN={cm[0][0]}  FP={cm[0][1]}")
print(f"  FN={cm[1][0]}  TP={cm[1][1]}")

# --- Examples ---
print("\n--- Sample predictions ---")
for i in [0, 100, 500, 1000, 5000]:
    text = X_test[i][:120]
    print(f"  true={y_test[i]} pred={y_prob[i]:.3f} → {text}...")
