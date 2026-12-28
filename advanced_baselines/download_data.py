"""Explicit opt-in downloader for the three official SNAP datasets."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

DATASETS = {
    'collegemsg': 'https://snap.stanford.edu/data/CollegeMsg.txt.gz',
    'email': 'https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz',
    'mathoverflow': 'https://snap.stanford.edu/data/sx-mathoverflow-a2q.txt.gz',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=DATASETS)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'data')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    url = DATASETS[args.dataset]
    target = args.output/url.rsplit('/',1)[1]
    if target.exists():
        raise FileExistsError(f'{target} already exists; preserve it or choose another output directory')
    partial = target.with_suffix(target.suffix+'.part')
    try:
        with urlopen(url, timeout=60) as response, partial.open('wb') as f:
            while chunk := response.read(1024*1024): f.write(chunk)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    metadata = {'dataset':args.dataset,'url':url,'bytes':target.stat().st_size,
        'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    target.with_suffix('.download.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(target.resolve())


if __name__ == '__main__': main()
