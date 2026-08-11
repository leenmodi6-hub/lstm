import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =====================================================
# LOAD MODEL
# =====================================================

print("Loading Model...")

model = load_model("models/lstm_text_generator.keras")

print("Model Loaded Successfully!")

# =====================================================
# LOAD TOKENIZER
# =====================================================

with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

print("Tokenizer Loaded!")

sequence_length = 20

# =====================================================
# TEXT GENERATION FUNCTION
# =====================================================

def generate_text(seed_text, next_words=30):

    generated = seed_text

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences([generated])[0]

        token_list = pad_sequences(
            [token_list],
            maxlen=sequence_length,
            padding="pre"
        )

        prediction = model.predict(token_list, verbose=0)

        predicted_index = np.argmax(prediction)

        output_word = ""

        for word, index in tokenizer.word_index.items():

            if index == predicted_index:
                output_word = word
                break

        if output_word == "":
            break

        generated += " " + output_word

    return generated

# =====================================================
# SAMPLE GENERATION
# =====================================================

print("\n")
print("=" * 60)
print("Generated Text")
print("=" * 60)

seed = "to be or not"

result = generate_text(seed, 40)

print("\nSeed:")
print(seed)

print("\nGenerated:")
print(result)

# =====================================================
# SAVE OUTPUT
# =====================================================

with open("outputs/generated_text.txt", "w", encoding="utf-8") as f:
    f.write(result)

print("\nGenerated text saved to outputs/generated_text.txt")