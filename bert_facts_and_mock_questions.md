# BERT: facts a committee can ask for, and mock questions

## The numbers

- Two sizes. BERT-base: 12 layers, 768 hidden size, 12 attention heads,
  110 million parameters. BERT-large: 24 layers, 1024 hidden, 16 heads,
  340 million parameters.
- Pretraining data: BooksCorpus (about 800 million words) plus English
  Wikipedia (about 2,500 million words), roughly 3.3 billion words total.
  Document-level text mattered, because NSP needs real sentence sequences.
- Vocabulary: about 30,000 WordPieces. Maximum sequence length 512.
- Masking: 15 percent of tokens chosen; of those, 80 percent become
  [MASK], 10 percent a random token, 10 percent stay unchanged.
- Pretraining cost: base trained 4 days on 16 TPU chips; large, 4 days
  on 64 TPU chips.
- Headline results: GLUE score 80.5 percent (a 7.7 point jump). SQuAD
  v1.1 test F1 of 93.2. SQuAD v2.0 test F1 of 83.1. SWAG accuracy 86.3
  percent. Improvements held across model sizes and tasks.

## What the ablations showed

- Removing NSP hurt QNLI, MNLI, and SQuAD scores.
- A left-to-right model (same setup, no bidirectionality) scored far
  worse, for example MNLI dropped from 84.4 to 77.0, and the gap was
  largest on token-level tasks.
- Bigger models helped on every task, even small ones, which the paper
  took as evidence that pretraining scale transfers.

## Mock oral questions, with model answers

**Q1. Why is BERT bidirectional when the models before it were not, and
what problem did that create?**
Earlier models read left to right because a language model predicting
the next word cannot be allowed to see it. That limits each word's
representation to its left context (or, in ELMo's case, to a shallow
combination of two one-directional passes). BERT's answer is to stop
predicting the next word and instead predict hidden words: mask some
tokens and reconstruct them from both sides. Because the answer is
replaced before the model sees the sentence, deep bidirectionality
becomes safe. That is the whole point of masked language modeling.

**Q2. Why mask 15 percent, and why the 80/10/10 split?**
Mask too little and each sentence teaches almost nothing; mask too
much and there is not enough context left to guess from. Fifteen
percent was the working balance. The split handles a mismatch:
[MASK] appears constantly in pretraining but never in fine-tuning,
so if every chosen token became [MASK], the model would learn that
only masked positions matter. Ten percent random replacements and
ten percent unchanged force the model to keep a good representation
of every token, since any of them might be the one being predicted.

**Q3. Walk me through BERT's input representation.**
Each token's input vector is a sum of three learned embeddings: a
WordPiece token embedding, a segment embedding that says whether the
token belongs to sentence A or sentence B, and a position embedding
for its place in the sequence. The sum goes through LayerNorm and
dropout before the first layer. The position embeddings are essential
because attention by itself has no sense of order. Two special tokens
frame the input: [CLS] at the start, whose final vector is used for
classification, and [SEP] between and after the sentences.

**Q4. How does fine-tuning differ from pretraining?**
Pretraining is self-supervised on billions of unlabeled words and
produces one general model. Fine-tuning keeps that entire model, adds
one small task-specific output layer, and trains everything end to
end on the task's labeled data, typically for two to four epochs with
a small learning rate. For sentence classification the [CLS] vector
feeds the output layer; for question answering, the model predicts
start and end positions of the answer span. The same pretrained model
served every task in the paper, which was the break from earlier
task-specific architectures.

**Q5. What did the paper's results actually establish?**
That a single deeply bidirectional pretrained model, fine-tuned with
one extra layer, beat specialized architectures on eleven tasks at
once: GLUE at 80.5, SQuAD v1.1 F1 of 93.2, large gains on SWAG. The
ablations matter as much as the scores: bidirectionality and model
scale each independently helped, which supported the claim that the
pretraining method, not task engineering, was doing the work.

**Q6. Where does BERT sit relative to ELMo and GPT?**
ELMo used two independent one-directional LSTMs and combined them
shallowly, and its features were fed into task-specific architectures.
GPT pretrained a left-to-right Transformer and fine-tuned it, which is
close to BERT's recipe except for direction. BERT's contribution is
deep bidirectionality through masking, plus the segment and [CLS]
machinery for sentence-pair tasks. The paper's left-to-right ablation
is the direct evidence that direction was the difference.
