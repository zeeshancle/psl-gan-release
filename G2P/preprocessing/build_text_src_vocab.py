# build_text_src_vocab.py
import pandas as pd
import re

def build_text_vocab(csv_path="how2sign_realigned_train.csv", output_path="Configs/src_vocab.txt"):
    # === SPECIAL TOKENS ===
    special_tokens = ["<pad>", "<unk>", "<s>", "</s>"]

    # === LOAD CSV ===
    df = pd.read_csv(csv_path, sep=",")

    # Drop empty sentences
    sentences = df["SENTENCE"].dropna().tolist()

    # === EXTRACT TOKENS ===
    all_tokens = []
    for sentence in sentences:
        sentence = sentence.strip().upper()                          # Uppercase
        sentence = re.sub(r"[^\w\s]", "", sentence)                  # Remove punctuation
        tokens = [t for t in sentence.split() if t.isalpha()]        # Keep only alphabetic words
        all_tokens.extend(tokens)

    # === CREATE VOCAB ===
    unique_tokens = sorted(set(all_tokens))
    vocab_tokens = special_tokens + unique_tokens

    # === SAVE TO FILE ===
    with open(output_path, "w", encoding="utf-8") as f:
        for token in vocab_tokens:
            f.write(token + "\n")

    print(f"  Saved {len(vocab_tokens)} tokens to: {output_path}")

# Allow CLI usage if needed
if __name__ == "__main__":
    build_text_vocab()
