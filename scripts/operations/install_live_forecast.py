"""Render and optionally install the daily forecast systemd user units.

python scripts/operations/install_live_forecast.py --python /path/to/.venv/bin/python --install
The ENTSO-E token stays in its existing credential file; its contents are never read by this installer.
"""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python', type=Path, required=True)
    p.add_argument('--token-file', type=Path, default=Path.home() / '.config/epgnn-forecast/entsoe.token')
    p.add_argument('--destination', type=Path, default=Path.home() / '.config/systemd/user')
    p.add_argument('--install', action='store_true', help='Write units, reload systemd and enable timers')
    args = p.parse_args()
    if not args.python.is_file() or not args.token_file.is_file():
        p.error('The Python executable and token file must exist')
    replacements = {'__ROOT__': str(ROOT), '__PYTHON__': str(args.python.absolute()), '__TOKEN_FILE__': str(args.token_file.absolute())}
    if any(any(char in value for char in '\n\r%"\\ ') for value in replacements.values()):
        p.error('This unit renderer expects paths without whitespace, quotes, backslashes or percent signs')
    if args.install:
        args.destination.mkdir(parents=True, exist_ok=True)
    for source in sorted((ROOT / 'deploy/systemd').glob('epgnn-live-*')):
        content = source.read_text()
        for key, value in replacements.items():
            content = content.replace(key, value)
        if args.install:
            (args.destination / source.name).write_text(content)
            print(f'Installed {source.name}')
        else:
            print(f'{source.name}\n{content}')
    if args.install:
        subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
        subprocess.run(['systemctl', '--user', 'enable', '--now', 'epgnn-live-forecast.timer', 'epgnn-live-outcomes.timer'], check=True)
        subprocess.run(['systemctl', '--user', 'list-timers', 'epgnn-live-*', '--no-pager'], check=True)


if __name__ == '__main__':
    main()
