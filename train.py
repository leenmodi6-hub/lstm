import os
import string
import pickle
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =====================================================
# 1. LOAD DATASET
# =====================================================

DATASET_PATH = "data/shakespeare.txt"

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    text = f.read()

print(f"Original Characters : {len(text):,}")

# =====================================================
# 2. PREPROCESSING
# =====================================================

print("\nPreprocessing...")

text = text.lower()
text = text.translate(str.maketrans("", "", string.punctuation))

tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

token_list = tokenizer.texts_to_sequences([text])[0]

# Reduce dataset size for faster training 
MAX_TOKENS = 200000

if len(token_list) > MAX_TOKENS:
    token_list = token_list[:MAX_TOKENS]

total_words = len(tokenizer.word_index) + 1

print("Vocabulary Size :", total_words)
print("Tokens Used     :", len(token_list))

# =====================================================
# 3. CREATE SEQUENCES
# =====================================================

sequence_length = 20

input_sequences = []

for i in range(sequence_length, len(token_list)):
    input_sequences.append(token_list[i-sequence_length:i+1])

input_sequences = np.array(input_sequences)

X = input_sequences[:, :-1]
y = input_sequences[:, -1]

print("\nInput Shape :", X.shape)
print("Output Shape:", y.shape)

# =====================================================
# 4. TRAIN / VALIDATION SPLIT
# =====================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples  :", len(X_train))
print("Validation Samples:", len(X_val))

# =====================================================
# 5. BUILD MODEL
# =====================================================

print("\nBuilding Model...")

model = Sequential([
    Embedding(
        input_dim=total_words,
        output_dim=100,
        input_length=sequence_length
    ),

    LSTM(150, return_sequences=True),

    Dropout(0.2),

    LSTM(150),

    Dense(total_words, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================================
# 6. CALLBACKS
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/lstm_text_generator.keras",
    save_best_only=True,
    monitor="val_loss"
)

# =====================================================
# 7. TRAIN MODEL
# =====================================================

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=128,
    callbacks=[early_stop, checkpoint]
)

# =====================================================
# 8. SAVE TOKENIZER
# =====================================================

with open("models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("\nTokenizer Saved.")

# =====================================================
# 9. SAVE MODEL
# =====================================================

model.save("models/lstm_text_generator.keras")

print("Model Saved.")

# =====================================================
# 10. PLOT LOSS
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig("outputs/loss_graph.png")

plt.show()

# =====================================================
# 11. FINAL MESSAGE
# =====================================================

print("\n" + "=" * 60)
print("Training Completed Successfully!")
print("=" * 60)

print("Saved Files:")
print("models/lstm_text_generator.keras")
print("models/tokenizer.pkl")
print("outputs/loss_graph.png")