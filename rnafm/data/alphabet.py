import re
import itertools
from typing import Sequence, Tuple, List, Union
RawMSA = Sequence[Tuple[str, str]]
import pickle

import shutil
import torch
from pathlib import Path
from .constants import proteinseq_toks, rnaseq_toks, rnaseq_3mer_toks

class Alphabet(object):
    def __init__(
        self,
        standard_toks: Sequence[str],
        prepend_toks: Sequence[str] = ("<null_0>", "<pad>", "<eos>", "<unk>"),
        append_toks: Sequence[str] = ("<cls>", "<mask>", "<sep>"),
        prepend_cls: bool = False,
        prepend_bos: bool = True,
        append_eos: bool = False,
        use_msa: bool = False,
    ):
        self.standard_toks = list(standard_toks)
        self.prepend_toks = list(prepend_toks)
        self.append_toks = list(append_toks)
        self.prepend_cls = prepend_cls
        self.prepend_bos = prepend_bos
        self.append_eos = append_eos
        self.use_msa = use_msa

        self.all_toks = list(self.prepend_toks)
        self.all_toks.extend(self.standard_toks)
        for i in range((8 - (len(self.all_toks) % 8)) % 8):   # padding dict to make its shape become 8 multiples
            self.all_toks.append(f"<null_{i  + 1}>")
        self.all_toks.extend(self.append_toks)

        self.tok_to_idx = {tok: i for i, tok in enumerate(self.all_toks)}

        self.unk_idx = self.tok_to_idx["<unk>"]
        self.padding_idx = self.get_idx("<pad>")
        self.cls_idx = self.get_idx("<cls>")
        self.bos_idx = self.get_idx("<bos>")
        self.mask_idx = self.get_idx("<mask>")
        self.eos_idx = self.get_idx("<eos>")
        # self.all_special_tokens = ['<eos>', '<unk>', '<pad>', '<cls>', '<mask>', "<bos>", "<inv>"]   # CJY  add <inv>, <bos>
        self.all_special_tokens = self.prepend_toks + self.append_toks
        self.unique_no_split_tokens = self.all_toks

    def __len__(self):
        return len(self.all_toks)

    def get_idx(self, tok):
        return self.tok_to_idx.get(tok, self.eos_idx if tok=="," else self.unk_idx)

    def get_tok(self, ind):
        return self.all_toks[ind]

    def to_dict(self):
        return self.tok_to_idx.copy()

    # ``prepend_cls`` and ``prepend_bos`` are INDEPENDENT flags, not two names for one
    # thing: an alphabet may prepend neither, either, or both, so a sequence is preceded
    # by 0, 1 or 2 special tokens (BioLM-Seq used both at one point -- see the commented
    # ``prepend_bos = True`` in from_architecture). Everything that sizes, offsets or
    # strips the leading tokens must go through the three properties below; testing one
    # flag silently mis-sizes every alphabet that happens to use the other.
    @property
    def prepend_toks_idx(self) -> List[int]:
        """Ids of the leading special tokens, in the order they are written."""
        idx = []
        if self.prepend_cls:
            idx.append(self.cls_idx)
        if self.prepend_bos:
            idx.append(self.bos_idx)
        return idx

    @property
    def num_prepend_toks(self) -> int:
        """How many special tokens sit in front of the sequence (0, 1 or 2)."""
        return int(self.prepend_cls) + int(self.prepend_bos)

    @property
    def num_append_toks(self) -> int:
        """How many special tokens follow the sequence."""
        return int(self.append_eos)

    def get_batch_converter(self, truncation_seq_length: int = None):
        if self.use_msa:
            return MSABatchConverter(self, truncation_seq_length)
        else:
            return BatchConverter(self, truncation_seq_length)

    # @classmethod
    # def from_architecture(cls, name: str) -> "Alphabet":
    #     if name in ("ESM-1", "protein_bert_base"):
    #         standard_toks = proteinseq_toks["toks"]
    #         prepend_toks: Tuple[str, ...] = ("<null_0>", "<pad>", "<eos>", "<unk>")
    #         append_toks: Tuple[str, ...] = ("<cls>", "<mask>", "<sep>")
    #         prepend_bos = True
    #         append_eos = False
    #         use_msa = False
    #     elif name in ("ESM-1b", "roberta_large"):
    #         standard_toks = proteinseq_toks["toks"]
    #         prepend_toks = ("<cls>", "<pad>", "<eos>", "<unk>")
    #         append_toks = ("<mask>",)
    #         prepend_bos = True
    #         append_eos = True
    #         use_msa = False
    #     elif name in ("MSA Transformer", "msa_transformer"):
    #         standard_toks = proteinseq_toks["toks"]
    #         prepend_toks = ("<cls>", "<pad>", "<eos>", "<unk>")
    #         append_toks = ("<mask>",)
    #         prepend_bos = True
    #         append_eos = False
    #         use_msa = True
    #     elif "invariant_gvp" in name.lower():
    #         standard_toks = proteinseq_toks["toks"]
    #         prepend_toks = ("<null_0>", "<pad>", "<eos>", "<unk>")
    #         append_toks = ("<mask>", "<cath>", "<af2>")
    #         prepend_bos = True
    #         append_eos = False
    #         use_msa = False
    #     else:
    #         raise ValueError("Unknown architecture selected")
    #     return cls(standard_toks, prepend_toks, append_toks, prepend_bos, append_eos, use_msa)

    # CJY at 2023.4.20 expand to RNA version
    @classmethod
    def from_architecture(cls, name: str, theme: str = "protein") -> "Alphabet":
        if theme == "protein":
            seq_toks = proteinseq_toks
        elif theme == "rna":
            seq_toks = rnaseq_toks
        elif theme == "rna-3mer":
            seq_toks = rnaseq_3mer_toks
        elif theme == "none":
            seq_toks = []
        else:
            raise Exception("Unknown theme {}".format(theme))

        if name in ("ESM-1", "protein_bert_base"):
            standard_toks = seq_toks["toks"]
            prepend_toks: Tuple[str, ...] = ("<null_0>", "<pad>", "<eos>", "<unk>")
            append_toks: Tuple[str, ...] = ("<cls>", "<mask>", "<sep>")
            prepend_cls = True
            prepend_bos = False
            append_eos = False
            use_msa = False
        elif name in ("ESM-1b", "roberta_large"):
            standard_toks = seq_toks["toks"]
            prepend_toks = ("<cls>", "<pad>", "<eos>", "<unk>")
            append_toks = ("<mask>",)
            prepend_cls = True
            prepend_bos = False
            append_eos = True
            use_msa = False
        elif name in ("MSA Transformer", "msa_transformer") or "msa" in name:
            standard_toks = seq_toks["toks"]
            prepend_toks = ("<cls>", "<pad>", "<eos>", "<unk>")
            append_toks = ("<mask>",)
            prepend_cls = True
            prepend_bos = False
            append_eos = False
            use_msa = True
        elif "invariant_gvp" in name.lower():
            standard_toks = seq_toks["toks"]
            prepend_toks = ("<null_0>", "<pad>", "<eos>", "<unk>")
            append_toks = ("<mask>", "<cath>", "<af2>")
            prepend_cls = False
            prepend_bos = True
            append_eos = False
            use_msa = False
        elif name in ("BioLM-Seq",):  # or name.startswith("biofm"):
            standard_toks = seq_toks["toks"]
            prepend_toks = ("<bos>", "<pad>", "<eos>", "<unk>", "<inv>", "<cls>")
            append_toks = ()
            prepend_cls = True
            prepend_bos = False  # True
            append_eos = False  # True
            use_msa = False
        elif name in ("BioLM-MSA",):  # or name.startswith("biofm"):
            standard_toks = seq_toks["toks"]
            prepend_toks = ("<bos>", "<pad>", "<eos>", "<unk>", "<inv>",)
            append_toks = ()
            prepend_cls = True
            prepend_bos = False  # True
            append_eos = False  # True
            use_msa = False
        elif name == "none":
            standard_toks = []
            prepend_toks = ("<bos>", "<pad>", "<eos>", "<unk>", "<inv>", "<cls>")
            append_toks = ()
            prepend_cls = False
            prepend_bos = False  # True
            append_eos = False  # True
            use_msa = False
        else:
            raise ValueError("Unknown architecture selected")
        return cls(standard_toks, prepend_toks, append_toks, prepend_cls, prepend_bos, append_eos, use_msa)

    def _tokenize(self, text) -> str:
        return text.split()

    def tokenize(self, text, **kwargs) -> List[str]:
        """
        Inspired by https://github.com/huggingface/transformers/blob/master/src/transformers/tokenization_utils.py
        Converts a string in a sequence of tokens, using the tokenizer.

        Args:
            text (:obj:`str`):
                The sequence to be encoded.

        Returns:
            :obj:`List[str]`: The list of tokens.
        """

        def split_on_token(tok, text):
            result = []
            split_text = text.split(tok)
            for i, sub_text in enumerate(split_text):
                # AddedToken can control whitespace stripping around them.
                # We use them for GPT2 and Roberta to have different behavior depending on the special token
                # Cf. https://github.com/huggingface/transformers/pull/2778
                # and https://github.com/huggingface/transformers/issues/3788
                # We strip left and right by default
                if i < len(split_text) - 1:
                    sub_text = sub_text.rstrip()
                if i > 0:
                    sub_text = sub_text.lstrip()

                if i == 0 and not sub_text:
                    result.append(tok)
                elif i == len(split_text) - 1:
                    if sub_text:
                        result.append(sub_text)
                    else:
                        pass
                else:
                    if sub_text:
                        result.append(sub_text)
                    result.append(tok)
            return result

        def split_on_tokens(tok_list, text):
            if not text.strip():
                return []

            tokenized_text = []
            text_list = [text]
            for tok in tok_list:
                tokenized_text = []
                for sub_text in text_list:
                    if sub_text not in self.unique_no_split_tokens:
                        tokenized_text.extend(split_on_token(tok, sub_text))
                    else:
                        tokenized_text.append(sub_text)
                text_list = tokenized_text

            return list(
                itertools.chain.from_iterable(
                    (
                        self._tokenize(token)
                        if token not in self.unique_no_split_tokens
                        else [token]
                        for token in tokenized_text
                    )
                )
            )

        no_split_token = self.unique_no_split_tokens
        tokenized_text = split_on_tokens(no_split_token, text)
        return tokenized_text

    def encode(self, text):
        # CJY 2025.6.1 to handle unk tokens
        return [self.get_idx(tok) for tok in self.tokenize(text)]
        # return [self.tok_to_idx[tok] for tok in self.tokenize(text)]


class BatchConverter(object):
    """Callable to convert an unprocessed (labels + strings) batch to a
    processed (labels + tensor) batch.
    """

    def __init__(self, alphabet, truncation_seq_length: int = None):
        self.alphabet = alphabet
        self.truncation_seq_length = truncation_seq_length

    # def __call__(self, raw_batch: Sequence[Tuple[str, str]]):
    #     # RoBERTa uses an eos token, while ESM-1 does not.
    #     batch_size = len(raw_batch)
    #     batch_labels, seq_str_list = zip(*raw_batch)
    #     seq_encoded_list = [self.alphabet.encode(seq_str) for seq_str in seq_str_list]
    #     if self.truncation_seq_length:
    #         seq_encoded_list = [seq_str[:self.truncation_seq_length] for seq_str in seq_encoded_list]
    #     max_len = max(len(seq_encoded) for seq_encoded in seq_encoded_list)
    #     tokens = torch.empty(
    #         (
    #             batch_size,
    #             max_len + int(self.alphabet.prepend_bos) + int(self.alphabet.append_eos),
    #         ),
    #         dtype=torch.int64,
    #     )
    #     tokens.fill_(self.alphabet.padding_idx)
    #     labels = []
    #     strs = []
    #
    #     for i, (label, seq_str, seq_encoded) in enumerate(
    #         zip(batch_labels, seq_str_list, seq_encoded_list)
    #     ):
    #         labels.append(label)
    #         strs.append(seq_str)
    #         if self.alphabet.prepend_bos:
    #             tokens[i, 0] = self.alphabet.cls_idx
    #         seq = torch.tensor(seq_encoded, dtype=torch.int64)
    #         tokens[
    #             i,
    #             int(self.alphabet.prepend_bos) : len(seq_encoded)
    #             + int(self.alphabet.prepend_bos),
    #         ] = seq
    #         if self.alphabet.append_eos:
    #             tokens[i, len(seq_encoded) + int(self.alphabet.prepend_bos)] = self.alphabet.eos_idx
    #
    #     return labels, strs, tokens

    def __call__(self, raw_batch: Sequence[Tuple[str, str]], k: int = 1):
        # RoBERTa uses an eos token, while ESM-1 does not.
        batch_size = len(raw_batch)
        max_len = max(len(seq_str)//k for _, seq_str in raw_batch)
        tokens = torch.empty(
            (
                batch_size,
                max_len
                + self.alphabet.num_prepend_toks
                + self.alphabet.num_append_toks,
            ),
            dtype=torch.int64,
        )
        tokens.fill_(self.alphabet.padding_idx)
        labels = []
        strs = []

        for i, (label, seq_str) in enumerate(raw_batch):
            labels.append(label)
            strs.append(seq_str)
            begin_offset = 0
            for prepend_idx in self.alphabet.prepend_toks_idx:
                tokens[i, begin_offset] = prepend_idx
                begin_offset += 1
            seq = torch.tensor(
                #[self.alphabet.get_idx(s) for s in seq_str], dtype=torch.int64
                [self.alphabet.get_idx(seq_str[i:i + k]) for i in range(0, len(seq_str), k)], dtype=torch.int64
            )
            tokens[i, begin_offset: len(seq_str)//k + begin_offset,] = seq
            if self.alphabet.append_eos:
                tokens[
                    i, len(seq_str)//k + begin_offset
                ] = self.alphabet.eos_idx

        return labels, strs, tokens


class MSABatchConverter(BatchConverter):
    def __call__(self, inputs: Union[Sequence[RawMSA], RawMSA]):
        if isinstance(inputs[0][0], str):
            # Input is a single MSA
            raw_batch: Sequence[RawMSA] = [inputs]  # type: ignore
        else:
            raw_batch = inputs  # type: ignore

        batch_size = len(raw_batch)
        max_alignments = max(len(msa) for msa in raw_batch)
        max_seqlen = max(len(msa[0][1]) for msa in raw_batch)

        tokens = torch.empty(
            (
                batch_size,
                max_alignments,
                max_seqlen
                + self.alphabet.num_prepend_toks
                + self.alphabet.num_append_toks,
            ),
            dtype=torch.int64,
        )
        tokens.fill_(self.alphabet.padding_idx)
        labels = []
        strs = []

        for i, msa in enumerate(raw_batch):
            msa_seqlens = set(len(seq) for _, seq in msa)
            if not len(msa_seqlens) == 1:
                raise RuntimeError(
                    "Received unaligned sequences for input to MSA, all sequence "
                    "lengths must be equal."
                )
            msa_labels, msa_strs, msa_tokens = super().__call__(msa)
            labels.append(msa_labels)
            strs.append(msa_strs)
            tokens[i, : msa_tokens.size(0), : msa_tokens.size(1)] = msa_tokens

        return labels, strs, tokens


def read_fasta(
    path,
    keep_gaps=True,
    keep_insertions=True,
    to_upper=False,
):
    with open(path, "r") as f:
        for result in read_alignment_lines(
            f, keep_gaps=keep_gaps, keep_insertions=keep_insertions, to_upper=to_upper
        ):
            yield result


def read_alignment_lines(
    lines,
    keep_gaps=True,
    keep_insertions=True,
    to_upper=False,
):
    seq = desc = None

    def parse(s):
        if not keep_gaps:
            s = re.sub("-", "", s)
        if not keep_insertions:
            s = re.sub("[a-z]", "", s)
        return s.upper() if to_upper else s

    for line in lines:
        # Line may be empty if seq % file_line_width == 0
        if len(line) > 0 and line[0] == ">":
            if seq is not None:
                yield desc, parse(seq)
            desc = line.strip().lstrip(">")
            seq = ""
        else:
            assert isinstance(seq, str)
            seq += line.strip()
    assert isinstance(seq, str) and isinstance(desc, str)
    yield desc, parse(seq)