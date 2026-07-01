import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping

# --- 1. Load & reshape ---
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

# --- 2. Sample 50k per class for speed ---
neg_sample = reviews[reviews["label"] == 0].sample(50000, random_state=42)
pos_sample = reviews[reviews["label"] == 1].sample(50000, random_state=42)
reviews = pd.concat([neg_sample, pos_sample]).sample(frac=1, random_state=42)

texts = reviews["text"].values
labels = reviews["label"].values
print(f"Using {len(reviews)} reviews (balanced)")

# --- 3. Split ---
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

# --- 4. Tokenize ---
VOCAB_SIZE = 15000
MAX_LEN = 150

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN)
X_val_seq = pad_sequences(tokenizer.texts_to_sequences(X_val), maxlen=MAX_LEN)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN)

# --- 5. Model ---
model = Sequential([
    Embedding(VOCAB_SIZE, 64),
    SpatialDropout1D(0.3),
    LSTM(32),
    Dropout(0.5),
    Dense(1, activation="sigmoid"),
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# --- 6. Train ---
history = model.fit(
    X_train_seq, y_train,
    validation_data=(X_val_seq, y_val),
    epochs=10,
    batch_size=256,
    callbacks=[EarlyStopping(patience=2, restore_best_weights=True)],
)

# --- 7. Save ---
model.save("model.keras")

word_index = tokenizer.word_index
vocab = {word: idx for word, idx in word_index.items() if idx < VOCAB_SIZE}
with open("tokenizer.json", "w") as f:
    json.dump(vocab, f)

print(f"\nModel saved to model.keras")
print(f"Tokenizer saved to tokenizer.json ({len(vocab)} words)")
