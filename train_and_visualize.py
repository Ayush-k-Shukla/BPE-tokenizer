from tokenizer import BasicTokenizer

if __name__ == '__main__':
    try:
        with open('training_data.txt', 'r', encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        print('training_data.txt not found in workspace root. Please add the file and re-run.')
        raise

    bt = BasicTokenizer()
    print('Training tokenizer (vocab_size=800)...')
    vocab = bt.train(text, vocab_size=800, verbose=False)
    print(f'Vocabulary size: {len(vocab)}')

    print('\nTop 50 merges:')
    for i, m in enumerate(bt.merges_preview(50), 1):
        print(f'{i:3d}: {m[0]!r} + {m[1]!r} -> {m[0]+m[1]!r}')

    sample = "Loving you was red"
    ids = bt.encode(sample)
    print('\nSample encode:')
    print(sample)
    print(ids)
    decoded = bt.decode(ids)
    print('\nDecoded back:')
    print(decoded)
