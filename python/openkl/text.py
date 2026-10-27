"""
OpenKL High-Performance Bare-Metal Tokenization Engine (openkl.text).
Phase 314: Multi-Threaded C++ BPE & WordPiece Tokenizer with direct NDArray tensor emission.
"""

from typing import List, Union, Optional, Dict, Any
import os

try:
    from . import _openkl
except (ImportError, ValueError):
    try:
        from .. import _openkl
    except ImportError:
        import _openkl

from .ndarray import NDArray
from .core.series import _parse_device

TokenizerType = getattr(_openkl, "TokenizerType", None)
TokenizerConfig = getattr(_openkl, "TokenizerConfig", None)
_NativeFastTokenizer = getattr(_openkl, "FastTokenizer", None)


class FastTokenizer:
    """
    Bare-Metal Multi-Threaded C++ BPE & WordPiece Tokenizer.
    Tokenizes raw text directly into 64-byte aligned NDArray integer tensors.
    """

    def __init__(
        self,
        vocab: Optional[Union[str, Dict[str, int], List[str]]] = None,
        merges: Optional[str] = None,
        config: Optional[Any] = None,
        tokenizer_type: str = "BPE",
        unk_token: str = "<unk>",
        bos_token: str = "<s>",
        eos_token: str = "</s>",
        pad_token: str = "<pad>",
        unk_token_id: int = 0,
        bos_token_id: int = -1,
        eos_token_id: int = -1,
        pad_token_id: int = -1,
        byte_fallback: bool = True,
    ):
        if config is None:
            cfg = TokenizerConfig()
            if tokenizer_type.upper() == "WORDPIECE":
                cfg.type = TokenizerType.WordPiece
            else:
                cfg.type = TokenizerType.BPE
            cfg.unk_token = unk_token
            cfg.bos_token = bos_token
            cfg.eos_token = eos_token
            cfg.pad_token = pad_token
            cfg.unk_token_id = unk_token_id
            cfg.bos_token_id = bos_token_id
            cfg.eos_token_id = eos_token_id
            cfg.pad_token_id = pad_token_id
            cfg.byte_fallback = byte_fallback
            self._config = cfg
        else:
            self._config = config

        self._tokenizer = _NativeFastTokenizer(self._config)

        # Ingest vocab if provided
        if vocab is not None:
            if isinstance(vocab, str):
                if vocab.endswith(".json"):
                    self._tokenizer.load_json(vocab)
                else:
                    self._tokenizer.load_vocab(vocab)
            elif isinstance(vocab, dict):
                for token, tid in vocab.items():
                    self._tokenizer.add_token(str(token), int(tid))
            elif isinstance(vocab, (list, tuple)):
                for tid, token in enumerate(vocab):
                    self._tokenizer.add_token(str(token), int(tid))

        # Ingest merges if provided
        if merges is not None:
            if isinstance(merges, str) and os.path.exists(merges):
                self._tokenizer.load_merges(merges)
            elif isinstance(merges, list):
                for rank, pair in enumerate(merges):
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        self._tokenizer.add_merge(str(pair[0]), str(pair[1]), int(rank))

    def add_token(self, token: str, id: int):
        self._tokenizer.add_token(str(token), int(id))

    def add_merge(self, first: str, second: str, rank: int):
        self._tokenizer.add_merge(str(first), str(second), int(rank))

    def add_special_token(self, token: str, id: int):
        self._tokenizer.add_special_token(str(token), int(id))

    def load_vocab(self, vocab_path: str) -> bool:
        return self._tokenizer.load_vocab(str(vocab_path))

    def load_merges(self, merges_path: str) -> bool:
        return self._tokenizer.load_merges(str(merges_path))

    def load_json(self, json_path: str) -> bool:
        return self._tokenizer.load_json(str(json_path))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.vocab_size

    def has_token(self, token: str) -> bool:
        return self._tokenizer.has_token(str(token))

    def token_to_id(self, token: str) -> int:
        return self._tokenizer.token_to_id(str(token))

    def id_to_token(self, id: int) -> str:
        return self._tokenizer.id_to_token(int(id))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(self._tokenizer.encode(str(text), bool(add_special_tokens)))

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode([int(t) for t in token_ids], bool(skip_special_tokens))

    def encode_to_tensor(
        self, text: str, add_special_tokens: bool = False, device: str = "cpu"
    ) -> NDArray:
        dev = _parse_device(device)
        raw = self._tokenizer.encode_to_tensor(str(text), bool(add_special_tokens), dev)
        return NDArray(raw)

    def encode_batch(
        self,
        texts: List[str],
        add_special_tokens: bool = False,
        num_threads: int = 0,
    ) -> List[List[int]]:
        return self._tokenizer.encode_batch(
            [str(t) for t in texts], bool(add_special_tokens), int(num_threads)
        )

    def decode_batch(
        self,
        batch_tokens: List[List[int]],
        skip_special_tokens: bool = True,
        num_threads: int = 0,
    ) -> List[str]:
        return self._tokenizer.decode_batch(
            [[int(t) for t in seq] for seq in batch_tokens],
            bool(skip_special_tokens),
            int(num_threads),
        )

    def encode_batch_to_tensor(
        self,
        texts: List[str],
        pad_id: int = -1,
        max_seq_len: int = -1,
        add_special_tokens: bool = False,
        device: str = "cpu",
        num_threads: int = 0,
    ) -> NDArray:
        dev = _parse_device(device)
        raw = self._tokenizer.encode_batch_to_tensor(
            [str(t) for t in texts],
            int(pad_id),
            int(max_seq_len),
            bool(add_special_tokens),
            dev,
            int(num_threads),
        )
        return NDArray(raw)

    @property
    def last_throughput_tokens_per_sec(self) -> float:
        return self._tokenizer.last_throughput_tokens_per_sec

    def __call__(self, text_or_batch: Union[str, List[str]], return_tensors: bool = False, **kwargs):
        if isinstance(text_or_batch, str):
            if return_tensors:
                return self.encode_to_tensor(text_or_batch, **kwargs)
            return self.encode(text_or_batch, **kwargs)
        else:
            if return_tensors:
                return self.encode_batch_to_tensor(text_or_batch, **kwargs)
            return self.encode_batch(text_or_batch, **kwargs)

    def __len__(self) -> int:
        return self.vocab_size

    def __getitem__(self, token: str) -> int:
        return self.token_to_id(token)


Tokenizer = FastTokenizer
