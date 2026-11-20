# BERT branch: learning kit

Paper: Devlin, Chang, Lee, and Toutanova (2018), "BERT: Pre-training of Deep
Bidirectional Transformers for Language Understanding."

Work through the files in this order. Each script runs on its own with only
numpy installed, and each one builds exactly one idea from the paper before
moving on.

1. `lesson1_wordpiece.py` — How BERT chops text into tokens. WordPiece splits
   rare words into pieces it knows, so almost nothing is truly unknown.
2. `lesson2_embeddings.py` — How a token becomes a vector. BERT adds three
   embeddings together: the word itself, which sentence it is in, and where
   it sits in the sequence.
3. `lesson3_attention.py` — The engine inside every layer. Scaled dot-product
   attention worked by hand on tiny numbers, then multi-head attention, then
   one full encoder layer.
4. `lesson4_mlm_nsp.py` — The two pretraining games that teach BERT language:
   masked language modeling (guess the hidden words) and next sentence
   prediction (did these two sentences really come one after the other).
5. `bert_facts_and_mock_questions.md` — The numbers a committee can ask for
   (model sizes, training data, headline results) and practice questions with
   model answers at oral-exam length.

The one-sentence version of the whole paper: earlier models read text in one
direction only, so BERT pretrained a deep Transformer in both directions at
once using two self-supervised games, and then fine-tuned that one model on
each task, beating everything before it.
