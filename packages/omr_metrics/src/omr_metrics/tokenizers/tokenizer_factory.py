from omr_metrics.valid_formats import VALID_FORMATS

from .abc_tokenizer import ABCTokenizer
from .kern_tokenizer import KernTokenizer
from .musicxml_tokenizer import MusicXMLTokenizer
from .tokenizer import Tokenizer


class TokenizerFactory:
    @staticmethod
    def new(format: str) -> Tokenizer:
        if format not in VALID_FORMATS:
            raise KeyError(
                f'{format} has no associated tokenizer defined. Valid formats are {VALID_FORMATS.keys()}'
            )

        if format == 'musicxml':
            return MusicXMLTokenizer()
        elif format == 'abc':
            return ABCTokenizer()
        elif format == 'kern' or format == 'humdrum':
            return KernTokenizer()
        else:
            raise AssertionError('Unreachable')
