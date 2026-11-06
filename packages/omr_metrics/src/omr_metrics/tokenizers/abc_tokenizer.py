from collections.abc import Iterator
from pathlib import Path

from .tokenizer import Tokenizer


class ABCTokenizer(Tokenizer):
    def to_tokens(self, file_path: Path) -> Iterator[str]:
        with open(file_path) as file:
            content = file.read()

        return content.replace('\n', ' ').replace(':', ': ').split()
