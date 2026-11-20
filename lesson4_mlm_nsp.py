# Lesson 4: the two pretraining games
# BERT is pretrained on unlabeled text with two games. Neither needs human
# labels, because the text itself supplies the answers.
#
# Game 1, Masked Language Modeling (MLM): hide some tokens and make the
# model guess them from BOTH sides. This is the trick that lets BERT be
# deeply bidirectional. A left-to-right model cannot be shown the answer
# hiding in the text; a masked model can, because the hidden word is
# replaced before the model sees the sentence.
#
# The paper's exact recipe: choose 15% of tokens. Of those chosen,
#   80% are replaced with [MASK]
#   10% are replaced with a random token
#   10% are left unchanged
# The model must still predict the original token in all three cases.
# The 10/10 split exists because [MASK] never appears in fine-tuning;
# if every chosen token were masked, the model would learn to only try
# hard on masked positions.
# Run: python3 lesson4_mlm_nsp.py

import random

random.seed(3)

tokens = "the cat sat on the mat and the dog runs fast".split()
print("Original:", tokens)

chosen = [i for i in range(len(tokens)) if random.random() < 0.15]
if not chosen:
    chosen = [4]
masked = tokens.copy()
labels = {}
for i in chosen:
    labels[i] = tokens[i]           # the answer the model must produce
    roll = random.random()
    if roll < 0.80:
        masked[i] = "[MASK]"
    elif roll < 0.90:
        masked[i] = random.choice(["zebra", "runs", "the"])
    # else: leave the token unchanged; the model still has to predict it

print("Model sees:", masked)
print("It must predict, at the chosen positions:", labels)
print("\nOnly the chosen positions count toward the loss. Every other")
print("position's prediction is ignored, which is why BERT learns from")
print("15% of each sentence per pass and needs a lot of text.")

print("\n--- Game 2: Next Sentence Prediction (NSP) ---")
pairs = [
    (("the cat sat on the mat", "the dog slept beside it"), "IsNext"),
    (("the cat sat on the mat", "stocks rose sharply today"), "NotNext"),
]
for (a, b), label in pairs:
    print(f"  A: {a}\n  B: {b}\n  -> {label}")
print("\nHalf the training pairs are true continuations, half are random")
print("pairings. The [CLS] token's final vector is used for this decision,")
print("which is why [CLS] later becomes the classification token in")
print("fine-tuning. The paper's ablations showed removing NSP hurt")
print("question answering and inference scores, though later work")
print("(RoBERTa) found it could be dropped with other changes.")

print("\nTotal pretraining loss = MLM loss + NSP loss. After pretraining,")
print("fine-tuning throws away the game heads, adds one small output")
print("layer for the real task, and trains everything together on the")
print("task's labeled data, usually for just a few epochs.")

# Try it: raise the masking rate to 50% and rerun. The paper chose 15%
# because masking more destroys too much of the context the model needs
# to guess from, and masking less teaches too little per sentence.
