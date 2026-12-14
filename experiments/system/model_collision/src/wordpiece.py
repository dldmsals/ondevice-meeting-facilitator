"""Minimal BERT/ELECTRA WordPiece tokenizer (cased, no accent stripping) for KoELECTRA vocab.txt.
Kept dependency-free so the runtime venv does not need transformers."""
import unicodedata


class WordPiece:
    def __init__(self, vocab_path, max_chars=100):
        self.vocab = {}
        for i, line in enumerate(open(vocab_path, encoding="utf-8")):
            self.vocab[line.rstrip("\n")] = i
        self.unk, self.cls, self.sep, self.pad = (self.vocab[t] for t in ("[UNK]", "[CLS]", "[SEP]", "[PAD]"))
        self.max_chars = max_chars

    @staticmethod
    def _is_punct(ch):
        cp = ord(ch)
        if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
            return True
        return unicodedata.category(ch).startswith("P")

    @staticmethod
    def _is_cjk(cp):
        return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
                or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)

    def _basic(self, text):
        out = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or unicodedata.category(ch) in ("Cc", "Cf") and ch not in "\t\n\r":
                continue
            if self._is_cjk(cp):
                out.append(f" {ch} ")
            elif ch.isspace():
                out.append(" ")
            elif self._is_punct(ch):
                out.append(f" {ch} ")
            else:
                out.append(ch)
        return "".join(out).split()

    def _wordpiece(self, word):
        if len(word) > self.max_chars:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end, cur = len(word), None
            while start < end:
                sub = word[start:end] if start == 0 else "##" + word[start:end]
                if sub in self.vocab:
                    cur = self.vocab[sub]; break
                end -= 1
            if cur is None:
                return [self.unk]
            ids.append(cur); start = end
        return ids

    def encode(self, text, seq_len=128):
        ids = [i for w in self._basic(text) for i in self._wordpiece(w)][:seq_len - 2]
        ids = [self.cls] + ids + [self.sep]
        n = len(ids)
        return ids + [self.pad] * (seq_len - n), [1] * n + [0] * (seq_len - n), n
