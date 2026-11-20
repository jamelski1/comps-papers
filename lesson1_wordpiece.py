# Lesson 1: WordPiece tokenization
# BERT does not read words. It reads pieces from a fixed vocabulary of about
# 30,000 entries. Common words are in the vocabulary whole. Rare words get
# split into pieces, and pieces that continue a word are written with ##.
# Run: python3 lesson1_wordpiece.py

# A tiny stand-in for BERT's real 30,000-piece vocabulary.
VOCAB = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "the", "cat", "sat", "on", "mat", "a", "dog", "runs", "fast",
    "play", "##ing", "##ed", "un", "##aff", "##able", ".",
]
VOCAB_SET = set(VOCAB)


def tokenize_word(word):
    """Split one word into WordPieces, greedy longest match first.

    At each position, take the LONGEST piece in the vocabulary that matches.
    The first piece is looked up as-is; every later piece needs ## in front.
    If no piece matches at some position, the whole word becomes [UNK].
    """
    pieces = []
    start = 0
    while start < len(word):
        end = len(word)
        found = None
        while end > start:
            candidate = word[start:end]
            if start > 0:
                candidate = "##" + candidate
            if candidate in VOCAB_SET:
                found = candidate
                break
            end -= 1
        if found is None:
            return ["[UNK]"]
        pieces.append(found)
        start = end
    return pieces


def tokenize(sentence):
    pieces = []
    for word in sentence.split():
        pieces.extend(tokenize_word(word))
    return pieces


print("Whole words the vocabulary knows:")
print("  'the cat sat'      ->", tokenize("the cat sat"))

print("\nA word built from pieces (play + ##ing):")
print("  'playing'          ->", tokenize_word("playing"))

print("\nA rarer word built from three pieces (un + ##aff + ##able):")
print("  'unaffable'        ->", tokenize_word("unaffable"))

print("\nA word with no matching pieces at all becomes [UNK]:")
print("  'xylophone'        ->", tokenize_word("xylophone"))

print("\nWhy this matters: with pieces, the model can still say something")
print("useful about a word it has never seen whole, because it has seen")
print("the pieces. Only a word with no usable pieces is truly unknown.")

# Try it: add "##s" and "jump" to VOCAB, then tokenize "jumps".
# Then remove "##able" and see what happens to "unaffable".
