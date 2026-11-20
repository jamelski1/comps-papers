# Lesson 2: BERT's input is three embeddings added together
# Before the first Transformer layer, every token becomes one vector built
# from three parts:
#   token embedding    - what the piece itself means
#   segment embedding  - sentence A or sentence B (there are only two)
#   position embedding - where the token sits (position 0, 1, 2, ...)
# BERT adds the three and runs the sum through LayerNorm. Real BERT uses
# 768 numbers per vector; here we use 4 so you can see every number.
# Run: python3 lesson2_embeddings.py

import numpy as np

np.random.seed(7)  # fixed, so the numbers below are the same every run

HIDDEN = 4  # stand-in for BERT's 768

tokens = ["[CLS]", "the", "cat", "sat", "[SEP]", "the", "dog", "runs", "[SEP]"]
token_ids = [2, 5, 6, 7, 3, 5, 11, 12, 3]          # each token's vocab id
segment_ids = [0, 0, 0, 0, 0, 1, 1, 1, 1]           # 0 = sentence A, 1 = B
position_ids = list(range(len(tokens)))             # 0, 1, 2, ...

VOCAB_SIZE = 20
token_table = np.random.randn(VOCAB_SIZE, HIDDEN).round(2)   # one row per token
segment_table = np.random.randn(2, HIDDEN).round(2)          # one row per segment
position_table = np.random.randn(10, HIDDEN).round(2)        # one row per position

i = 2  # look at "cat", the third token
print(f"Token '{tokens[i]}' (position {i}, sentence A):")
print("  token embedding   ", token_table[token_ids[i]])
print("  segment embedding ", segment_table[segment_ids[i]])
print("  position embedding", position_table[position_ids[i]])

summed = token_table[token_ids[i]] + segment_table[segment_ids[i]] + position_table[position_ids[i]]
print("  added together    ", summed.round(2))


def layer_norm(x, eps=1e-12):
    return (x - x.mean()) / np.sqrt(x.var() + eps)


print("  after LayerNorm   ", layer_norm(summed).round(2))

print("\nThe same word in the other sentence gets a different vector,")
print("because its segment and position parts differ:")
j = 5  # the second "the", first token of sentence B
other = token_table[token_ids[j]] + segment_table[segment_ids[j]] + position_table[position_ids[j]]
print(f"  'the' in sentence A, position 1:",
      (token_table[5] + segment_table[0] + position_table[1]).round(2))
print(f"  'the' in sentence B, position 5:", other.round(2))

print("\nThat is the whole input layer. Everything BERT knows about word")
print("order and sentence membership enters through these two extra tables,")
print("because the attention in lesson 3 cannot see order on its own.")

# Try it: print the summed vector for [MASK] if it replaced "cat" at
# position 2 (token id 4). The position and segment parts stay the same;
# only the token part changes. That sameness is what lesson 4 relies on.
