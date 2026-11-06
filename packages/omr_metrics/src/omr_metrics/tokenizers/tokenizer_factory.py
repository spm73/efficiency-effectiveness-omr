from .abc_tokenizer import ABCTokenizer
from .kern_tokenizer import KernTokenizer
from .musicxml_tokenizer import MusicXMLTokenizer
from .tokenizer import Tokenizer

VALID_FORMATS = {'musicxml', 'abc', 'kern', 'humdrum'}


class TokenizerFactory:
    @staticmethod
    def new(format: str) -> Tokenizer:
        if format == 'musicxml':
            return MusicXMLTokenizer()
        elif format == 'abc':
            return ABCTokenizer()
        elif format == 'kern' or format == 'humdrum':
            return KernTokenizer()
        else:
            raise ValueError(
                f'{format} has no associated tokenizer defined. Valid formats are {VALID_FORMATS}'
            )
