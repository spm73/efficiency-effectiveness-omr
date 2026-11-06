from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path


class Tokenizer(ABC):
    @abstractmethod
    def to_tokens(self, file_path: Path) -> Iterator[str]:
        pass
