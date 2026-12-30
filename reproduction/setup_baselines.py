"""Install only the recorded source files. No upstream script runs during setup."""
from pathlib import Path
from urllib.request import Request, urlopen
import argparse
import hashlib
import io
import json
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ADV = ROOT / 'advanced_baselines'
LOCK = json.loads((HERE/'sources.json').read_text('utf-8'))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def validate(data, expected, tag):
    if digest(data) != expected:
        raise ValueError(f'SHA-256 mismatch for {tag}. No existing file will be replaced.')

def obtain(entry, cache, offline):
    path = cache/entry['cache'] if cache else None
    if path and path.is_file():
        data = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f'Provide {entry["cache"]} in --cache or allow downloads.')
    else:
        req = Request(entry['url'], headers={'User-Agent':'VCTC-reproduction'})
        with urlopen(req, timeout=120) as stream:
            data = stream.read()
    if 'archive_sha256' not in entry:
        return {entry['cache']: data}
    # GitHub may repack a commit ZIP. The allowlisted source bytes are authoritative.
    if digest(data) != entry['archive_sha256']:
        print('Archive packaging differs for', entry['name'], 'checking each locked file.')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        prefix = Path(entry['target']).name
        return {fn:archive.read(prefix+'/'+fn) for fn in entry['files']}

def setup(check=False, offline=False, cache=None, classical_only=False):
    pending = {}
    def need(path, expected):
        if path.exists():
            validate(path.read_bytes(), expected, path)
            return False
        if check:
            raise FileNotFoundError(path)
        return True

    for filename, expected in LOCK['inputs'].items():
        dest = ADV/'data'/filename
        if need(dest, expected):
            data = (ROOT/'experiments'/'core'/'data'/filename).read_bytes()
            validate(data, expected, filename)
            pending[dest] = data
    for entry in LOCK['sources']:
        if classical_only and 'archive_sha256' in entry:
            continue
        dest = ADV/entry['target']
        missing = [name for name,h in entry['files'].items() if need(dest/name,h)]
        if missing:
            files = obtain(entry, cache, offline)
            for name,h in entry['files'].items():
                validate(files[name], h, entry['name']+'/'+name)
            for name in missing:
                pending[dest/name] = files[name]
        print('Verified',entry['name'],entry['commit'],len(entry['files']),'file(s)')
    for p, data in pending.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f:
            f.write(data)
    print('Verified all three SNAP files. Files added:',len(pending))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Check installed data and sources without writing or downloading')
    parser.add_argument('--offline',action='store_true',help='Disable downloads')
    parser.add_argument('--cache',type=Path,help='Use the original archives and .py files named in sources.json')
    parser.add_argument('--classical-only',action='store_true',help='Install the datasets, Base3 and TOLP only')
    setup(**vars(parser.parse_args()))
