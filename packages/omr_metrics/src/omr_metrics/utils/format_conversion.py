from pathlib import Path

import music21

# format alias: (format, extension)
VALID_FORMATS = {
    'musicxml': ('musicxml', '.musicxml'),
    'abc': ('abc', '.abc'),
    'kern': ('humdrum', '.krn'),
    'humdrum': ('humdrum', '.krn'),
}


def convert_to(format: str, file: Path, is_ground_truth: bool = False) -> None:
    if format not in VALID_FORMATS:
        raise KeyError(f'Unsupported format: {format}')

    output_dir = Path(
        '/tmp/omr_metrics_converted/ground_truth'
        if is_ground_truth
        else '/tmp/omr_metrics_converted/inference'
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    score = music21.converter.parse(str(file))

    m21_format, extension = VALID_FORMATS[format]
    output_path = output_dir / f'{file.stem}{extension}'
    score.write(m21_format, fp=str(output_path))
