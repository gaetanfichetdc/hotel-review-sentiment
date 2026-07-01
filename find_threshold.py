import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

df = pd.read_csv("data/tripadvisor_hotel_reviews.csv")
df = df[df["Rating"] != 3]
df["label"] = (df["Rating"] >= 4).astype(int)

texts  = df["Review"].values
labels = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

tokenizer  = Tokenizer(num_words=20000, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=200)

model  = load_model("model.keras")
y_prob = model.predict(X_test_seq).flatten()

best_t, best_f1 = 0.5, 0

for t in np.arange(0.2, 0.8, 0.05):
	y_pred = (y_prob >= t).astype(int)
	
	f1_neg = f1_score(y_test, y_pred, pos_label=0)
	f1_pos = f1_score(y_test, y_pred, pos_label=1)

	macro  = (f1_neg + f1_pos) / 2

	print(f"	t = {t:.2f} //  f1_neg = {f1_neg:.3f} // f1_pos = {f1_pos:.3f} // macro = {macro:.3f}")

	if macro > best_f1:
		best_f1 = macro
		best_t = t 

print(f"\nBest threshold: {best_t:.2f} (macro F1: {best_f1:.3f})") 
