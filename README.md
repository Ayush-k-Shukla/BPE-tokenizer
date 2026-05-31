Usage — BasicTokenizer

Quick start (train on training_data.txt):

1. Ensure `training_data.txt` is in the repository root (same folder as these scripts).
2. Run the training + visualization script:

```bash
python train_and_visualize.py
```

This trains a small BPE-style tokenizer on the text file, prints the top merges, and shows a small encode/decode demo.

Notes and tips:

- `vocab_size` controls how many subword merges are learned. Smaller sizes keep mostly characters; larger sizes learn common subwords.
- `</w>` is used internally to mark the end of a word. Decoding removes it and restores spaces.
- This implementation is intentionally simple for learning purposes; real tokenizers include persistent save/load, special tokens, and more robust unknown-token handling.
