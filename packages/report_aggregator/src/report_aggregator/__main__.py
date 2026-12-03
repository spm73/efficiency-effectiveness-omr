import argparse
import json
from pathlib import Path
from typing import Any

from .report_aggregator import report_aggregator


def _parse_metadata(entries: list[str] | None) -> dict[str, Any] | None:
    if not entries:
        return None
    metadata: dict[str, Any] = {}
    for entry in entries:
        stripped = entry.strip()
        if stripped.startswith('{'):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSON metadata: {exc}') from exc
            if not isinstance(parsed, dict):
                raise ValueError('JSON metadata must be an object.')
            metadata.update(parsed)
        else:
            key, sep, value = entry.partition('=')
            key = key.strip()
            if not sep or not key:
                raise ValueError(
                    f'Invalid metadata entry {entry!r}; expected KEY=VALUE or JSON object.'
                )
            metadata[key] = value.strip()
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Aggregate OMR pipeline stage reports and generate report_viewer.html.'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Directory containing stage reports and where report.json and report_viewer.html will be saved.',
    )
    parser.add_argument(
        '--metadata',
        action='append',
        metavar='KEY=VALUE',
        default=None,
        help='Optional run metadata as KEY=VALUE (repeatable) or a JSON object string.',
    )

    args = parser.parse_args()

    try:
        metadata = _parse_metadata(args.metadata)
    except ValueError as exc:
        parser.error(str(exc))

    report_aggregator(output_dir=args.output_dir, metadata=metadata)


if __name__ == '__main__':
    main()
