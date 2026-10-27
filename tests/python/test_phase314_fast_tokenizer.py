"""
Unit and integration test suite for Phase 314:
Bare-Metal Multi-Threaded C++ BPE & WordPiece Tokenizer.
"""

import os
import json
import tempfile
import pytest
import numpy as np
import openkl as okl


class TestPhase314FastTokenizer:

    @pytest.fixture(autouse=True)
    def setup_tmpdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.tmpdir = tmpdir
            yield

    def test_bpe_tokenization_and_merges(self):
        # 1. Build a small BPE vocabulary and merge table
        vocab = {
            "<unk>": 0,
            "<s>": 1,
            "</s>": 2,
            "<pad>": 3,
            "t": 4, "h": 5, "e": 6, "q": 7, "u": 8, "i": 9, "c": 10, "k": 11,
            "th": 12, "he": 13, "the": 14, "qu": 15, "ic": 16, "ck": 17, "quick": 18,
            "f": 19, "o": 20, "x": 21, "ox": 22, "fox": 23,
            " ": 24, "Ġ": 25
        }
        merges = [
            ("t", "h"),     # rank 0: "th"
            ("th", "e"),    # rank 1: "the"
            ("q", "u"),     # rank 2: "qu"
            ("i", "c"),     # rank 3: "ic"
            ("ic", "k"),    # rank 4: "ick"
            ("qu", "ick"),  # rank 5: "quick"
            ("o", "x"),     # rank 6: "ox"
            ("f", "ox"),    # rank 7: "fox"
        ]

        tok = okl.text.Tokenizer(vocab=vocab, merges=merges, tokenizer_type="BPE")
        assert len(tok) == len(vocab)
        assert tok.has_token("the")
        assert tok.token_to_id("the") == 14

        # Encode "the quick fox"
        encoded = tok.encode("the quick fox")
        assert 14 in encoded  # "the"
        assert 18 in encoded  # "quick"
        assert 23 in encoded  # "fox"

        # Decode
        decoded = tok.decode(encoded)
        assert "the" in decoded and "quick" in decoded and "fox" in decoded

    def test_wordpiece_tokenization(self):
        vocab = {
            "[UNK]": 0,
            "[CLS]": 1,
            "[SEP]": 2,
            "[PAD]": 3,
            "un": 4,
            "##touch": 5,
            "##able": 6,
            "untouchable": 7,
            "play": 8,
            "##ing": 9,
            "playing": 10
        }
        tok = okl.text.Tokenizer(
            vocab=vocab,
            tokenizer_type="WordPiece",
            unk_token="[UNK]",
            bos_token="[CLS]",
            eos_token="[SEP]",
            pad_token="[PAD]",
            unk_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=3
        )

        encoded = tok.encode("playing", add_special_tokens=True)
        assert encoded[0] == 1   # [CLS]
        assert 10 in encoded     # "playing"
        assert encoded[-1] == 2  # [SEP]

        # Subword decomposition when full word is not in vocab: "play" + "##ing"
        tok2 = okl.text.Tokenizer(
            vocab={
                "[UNK]": 0,
                "play": 1,
                "##ing": 2
            },
            tokenizer_type="WordPiece",
            unk_token="[UNK]",
            unk_token_id=0
        )
        sub_encoded = tok2.encode("playing")
        assert sub_encoded == [1, 2]
        assert tok2.decode(sub_encoded) == "playing"

    def test_direct_tensor_emission_and_batch_padding(self):
        vocab = {
            "<unk>": 0,
            "<pad>": 1,
            "hello": 2,
            "world": 3,
            "openkl": 4,
            "accelerates": 5,
            "ai": 6
        }
        tok = okl.text.Tokenizer(vocab=vocab, pad_token="<pad>", pad_token_id=1)

        # 1. 1D Tensor Emission
        t1 = tok.encode_to_tensor("hello world")
        assert isinstance(t1, okl.NDArray)
        assert t1.ndim == 1
        assert t1.shape == (2,)
        np.testing.assert_array_equal(np.array(t1), [2, 3])

        # 2. 2D Batch Tensor with Padding
        texts = [
            "hello world",
            "openkl accelerates ai",
            "ai"
        ]
        batch_tensor = tok.encode_batch_to_tensor(texts, pad_id=1)
        assert isinstance(batch_tensor, okl.NDArray)
        assert batch_tensor.ndim == 2
        assert batch_tensor.shape == (3, 3)

        arr = np.array(batch_tensor)
        # Row 0: hello world <pad>
        assert arr[0, 0] == 2 and arr[0, 1] == 3 and arr[0, 2] == 1
        # Row 1: openkl accelerates ai
        assert arr[1, 0] == 4 and arr[1, 1] == 5 and arr[1, 2] == 6
        # Row 2: ai <pad> <pad>
        assert arr[2, 0] == 6 and arr[2, 1] == 1 and arr[2, 2] == 1

    def test_multithreaded_batch_throughput(self):
        vocab = {f"word_{i}": i for i in range(1000)}
        vocab["<unk>"] = 9999
        tok = okl.text.Tokenizer(vocab=vocab)

        corpus = [f"word_{i % 1000} word_{(i + 1) % 1000} word_{(i + 2) % 1000}" for i in range(2000)]

        # Encode with 4 worker threads
        batch_ids = tok.encode_batch(corpus, num_threads=4)
        assert len(batch_ids) == len(corpus)
        for seq in batch_ids:
            assert len(seq) == 3

        # Throughput accounted
        tps = tok.last_throughput_tokens_per_sec
        assert tps > 0.0

    def test_unicode_and_byte_fallback(self):
        vocab = {
            "<unk>": 0,
            "robot": 1,
            "<0xF0>": 2,
            "<0x9F>": 3,
            "<0xA4>": 4,
            "<0x96>": 5  # UTF-8 bytes for 🤖
        }
        tok = okl.text.Tokenizer(vocab=vocab, byte_fallback=True)

        encoded = tok.encode("robot 🤖")
        assert 1 in encoded
        # Bytes for emoji fallback
        assert any(id_val in [2, 3, 4, 5] for id_val in encoded)

    def test_json_vocab_loading(self):
        json_path = os.path.join(self.tmpdir, "vocab.json")
        sample_dict = {
            "<unk>": 0,
            "transformer": 100,
            "kernel": 200,
            "openkl": 300
        }
        with open(json_path, "w") as f:
            json.dump(sample_dict, f)

        tok = okl.text.Tokenizer(vocab=json_path)
        assert tok.vocab_size == 4
        assert tok.token_to_id("openkl") == 300
        assert tok.id_to_token(100) == "transformer"
