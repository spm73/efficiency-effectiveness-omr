from pathlib import Path


class ConversionException(Exception):
    def __init__(self, path: Path, cause: Exception | None = None) -> None:
        self.path = path.absolute()
        self.cause = cause
        self._err_msg = f'Error converting file {self.path}'
        if cause is not None:
            self._err_msg += f': {type(cause).__name__}: {cause}'
        super().__init__(self._err_msg)
