"""Prepare or install the requested daily ENTSO-E gap-repair user timer."""
import argparse
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python',type=Path,required=True)
    parser.add_argument('--token-file',type=Path,default=Path.home()/'.config/epgnn-forecast/entsoe.token')
    parser.add_argument('--install',action='store_true')
    args=parser.parse_args()
    if not args.python.is_file() or not args.token_file.is_file():raise FileNotFoundError('Python interpreter or existing ENTSO-E credential file is missing')
    service=(ROOT/'deploy/epgnn-entsoe-sync.service.in').read_text()
    for name,value in {'ROOT':str(ROOT),'PYTHON':str(args.python.absolute()),'TOKEN_FILE':str(args.token_file.absolute())}.items():service=service.replace('__'+name+'__',value)
    output=Path.home()/'.config/systemd/user' if args.install else ROOT/'runs/entsoe-sync-units'
    output.mkdir(parents=True,exist_ok=True)
    (output/'epgnn-entsoe-sync.service').write_text(service)
    (output/'epgnn-entsoe-sync.timer').write_text((ROOT/'deploy/epgnn-entsoe-sync.timer').read_text())
    if args.install:
        subprocess.run(['systemctl','--user','daemon-reload'],check=True)
        subprocess.run(['systemctl','--user','enable','--now','epgnn-entsoe-sync.timer'],check=True)
    print('Prepared units in',output)


if __name__=='__main__':main()
