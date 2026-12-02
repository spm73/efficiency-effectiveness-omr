import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run a script that generates the model inference and resource evaluation.'
    )
    parser.add_argument(
        '--script',
        type=Path,
        required=True,
        help='Path to the Python script to execute.',
    )
    args = parser.parse_args()

    script_path: Path = args.script
    if not script_path.is_file():
        parser.error(f'Script not found: {script_path}')

    result = subprocess.run([sys.executable, str(script_path)])
    if result.returncode != 0:
        sys.exit(result.returncode)


if __name__ == '__main__':
    main()
