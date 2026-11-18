from pathlib import Path

import music21

from omr_metrics.valid_formats import VALID_FORMATS

from .conversion_exception import ConversionException


def convert_to(format: str, file: Path, is_ground_truth: bool = False) -> None:
    if format not in VALID_FORMATS:
        raise KeyError(
            f'Unsupported format: {format}. Valid formats are {VALID_FORMATS.keys()}'
        )

    output_dir = Path(
        f'/tmp/omr_metrics_converted/{format}/ground_truth'
        if is_ground_truth
        else f'/tmp/omr_metrics_converted/{format}/inference'
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Conversions to format {format} stored in {output_dir}')

    try:
        score = music21.converter.parse(str(file))
    except Exception as e:
        raise ConversionException(file, e) from e

    m21_format, extension = VALID_FORMATS[format]
    output_path = output_dir / f'{file.stem}{extension}'
    try:
        score.write(m21_format, fp=str(output_path))
    except Exception as e:
        raise ConversionException(file, e) from e
