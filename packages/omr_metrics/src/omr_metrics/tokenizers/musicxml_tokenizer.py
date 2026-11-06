import re
from collections.abc import Iterator
from pathlib import Path

from .tokenizer import Tokenizer


class MusicXMLTokenizer(Tokenizer):
    def to_tokens(self, file_path: Path) -> Iterator[str]:
        with open(file_path, encoding='utf-8') as file:
            content = file.read()

        tokens = [t.strip() for t in re.findall(r'<[^>]+>|[^<]+', content) if t.strip()]
        return tokens
