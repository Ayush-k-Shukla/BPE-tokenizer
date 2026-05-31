class BasicTokenizer:
    def __init__(self):
        # learned merge operations, stored in the order they were created
        self.merges = []
        # token -> id mapping
        self.vocab = {}
        # id -> token mapping, built after training
        self.id_to_token = {}

    def _get_vocab_from_text(self, text):
        # split text into words and count how often each word appears
        words = text.strip().split()
        freq = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1
        # represent each word as a tuple of characters plus a special end-of-word marker
        tokens = {tuple(list(w) + ['</w>']): c for w, c in freq.items()}
        return tokens

    def _get_pair_scores(self, tokens):
        # count all adjacent symbol pairs across the corpus
        pairs = {}
        for token_seq, freq in tokens.items():
            prev = token_seq[0]
            for cur in token_seq[1:]:
                pair = (prev, cur)
                pairs[pair] = pairs.get(pair, 0) + freq
                prev = cur
        return pairs

    def train(self, text, vocab_size, verbose=False):
        # build initial tokens from the training text
        tokens = self._get_vocab_from_text(text)
        # start the vocabulary with all single characters and special symbols
        vocab = {c: i for i, c in enumerate(sorted({s for seq in tokens for s in seq}))}
        merges = []

        print(f"Vocab length from data: {len((vocab))}")

        # repeatedly merge the most common pair until we reach the target vocab size
        while len(vocab) < vocab_size:
            pairs = self._get_pair_scores(tokens)
            if not pairs:
                break
            best_pair = max(pairs.items(), key=lambda x: x[1])[0]
            merges.append(best_pair)
            if verbose:
                print(f"Merging pair: {best_pair} freq={pairs[best_pair]}")

            new_tokens = {}
            a, b = best_pair
            merged_symbol = a + b
            # apply this merge to every token sequence
            for seq, freq in tokens.items():
                out = []
                i = 0
                while i < len(seq):
                    if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                        out.append(merged_symbol)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_tokens[tuple(out)] = new_tokens.get(tuple(out), 0) + freq
            tokens = new_tokens

            # add the new merged token to the vocabulary
            if merged_symbol not in vocab:
                vocab[merged_symbol] = len(vocab)

            # safety stop if merges grow too large
            if len(merges) > vocab_size * 5:
                break

        # finalize token -> id and id -> token maps
        self.vocab = {t: i for i, t in enumerate(sorted(vocab, key=lambda k: vocab[k]))}
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.merges = merges
        print(f"Total merges done: {len(merges)}")
        # print(vocab)
        # print(self.id_to_token)
        return self.vocab

    def _tokenize_word(self, word):
        # start with characters plus end-of-word marker
        seq = list(word) + ['</w>']
        if not self.merges:
            return seq
        # fast lookup for merges by joined symbol string
        merges_set = {a + b: (a, b) for (a, b) in self.merges}
        changed = True
        while changed:
            changed = False
            i = 0
            out = []
            while i < len(seq):
                if i < len(seq) - 1:
                    pair = seq[i] + seq[i + 1]
                    if pair in merges_set:
                        out.append(pair)
                        i += 2
                        changed = True
                        continue
                out.append(seq[i])
                i += 1
            seq = out
        return seq

    def encode(self, text):
        ids = []
        for w in text.strip().split():
            toks = self._tokenize_word(w)
            for t in toks:
                if t in self.vocab:
                    ids.append(self.vocab[t])
                else:
                    # fallback for new tokens: encode each character separately
                    for ch in list(t):
                        ids.append(self.vocab.get(ch, -1))
        return ids

    def decode(self, ids):
        toks = [self.id_to_token.get(i, '') for i in ids]
        out = ''
        for t in toks:
            if t.endswith('</w>'):
                out += t[:-4] + ' '
            else:
                out += t
        return out.strip()

    def merges_preview(self, n=50):
        # return the first n learned merges for inspection
        return self.merges[:n]
