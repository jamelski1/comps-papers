# Lesson 3: attention, worked by hand
# Attention lets each token look at every other token and decide how much
# each one matters to it. Three roles, all computed from the same input:
#   Query - what this token is looking for
#   Key   - what each token advertises about itself
#   Value - what each token actually hands over if attended to
# Score = how well a query matches a key. BERT divides the scores by
# sqrt(d) before the softmax so they do not grow too large; that is the
# "scaled" in scaled dot-product attention.
# Run: python3 lesson3_attention.py

import numpy as np

np.set_printoptions(precision=2, suppress=True)

# Three tokens, vectors of size 4 (pretend these came from lesson 2).
X = np.array([
    [1.0, 0.0, 1.0, 0.0],   # token 0
    [0.0, 1.0, 0.0, 1.0],   # token 1
    [1.0, 1.0, 0.0, 0.0],   # token 2
])

# Identity projections keep the arithmetic visible. Real BERT learns
# three different weight matrices here.
Q = X
K = X
V = X

d = Q.shape[1]
scores = Q @ K.T / np.sqrt(d)
print("Step 1: match scores (query against every key), scaled:")
print(scores)


def softmax(rows):
    e = np.exp(rows - rows.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


weights = softmax(scores)
print("\nStep 2: softmax turns each row into weights that sum to 1:")
print(weights)

output = weights @ V
print("\nStep 3: each token's new vector is the weighted mix of values:")
print(output)
print("\nRead row 0 as: token 0 rebuilt itself mostly from the tokens its")
print("query matched best. No position information appears anywhere in")
print("these three steps, which is why lesson 2's position embeddings")
print("have to exist.")

# --- Multi-head: run attention several times in parallel on slices ---
print("\n--- Multi-head attention: 2 heads, each seeing half the vector ---")


def attention(x):
    s = x @ x.T / np.sqrt(x.shape[1])
    return softmax(s) @ x


head1 = attention(X[:, :2])   # head 1 sees dimensions 0-1
head2 = attention(X[:, 2:])   # head 2 sees dimensions 2-3
combined = np.concatenate([head1, head2], axis=1)
print("Heads concatenated back to full size (a learned output matrix")
print("would normally mix them again; here it is skipped on purpose):")
print(combined)

print("\nBERT-base runs 12 heads in parallel in each of its 12 layers.")
print("Different heads learn to track different relations, for example")
print("one head may link a pronoun to the noun it refers to.")

# Try it: change token 2's vector so it matches token 0 exactly, and
# watch token 0's weights shift toward it in step 2.
