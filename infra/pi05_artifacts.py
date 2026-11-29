"""Validated staging for π0.5's local tokenizer."""
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from sentencepiece import SentencePieceProcessor


def stage_tokenizer(path):
    if path.is_file():
        try:
            SentencePieceProcessor(model_file=str(path))
        except (OSError, RuntimeError):
            pass
        else:
            return
    with TemporaryDirectory(prefix=".tokenizer-", dir=path.parent) as scratch:
        staged = type(path)(scratch) / path.name
        urlretrieve("https://storage.googleapis.com/big_vision/paligemma_tokenizer.model", staged)
        SentencePieceProcessor(model_file=str(staged))
        staged.replace(path)
