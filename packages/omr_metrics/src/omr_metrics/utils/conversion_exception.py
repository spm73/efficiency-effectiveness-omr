from pathlib import Path


class ConversionException(Exception):
    def __init__(self, path: Path, cause: Exception) -> None:
        self.path = path.absolute()
        self.cause = cause
        self._err_msg = f'Error converting file {self.path}: {type(self.cause).__name__}: {self.cause}'
        super().__init__(self._err_msg)
