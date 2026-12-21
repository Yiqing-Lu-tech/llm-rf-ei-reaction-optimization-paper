"""Fetch benchmark inputs from their original sources and verify their SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from subprocess import CalledProcessError, run
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / 'benchmark-sources.json').read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'SHA-256 mismatch for {path.name}. Check the source version.')


def fetch(source, root, check_only):
    destination = root / source['path']
    if destination.is_file() or check_only:
        verify(destination, source['sha256'])
        return 'verified existing file'

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='benchmark-', dir=destination.parent) as tmp:
        payload = Path(tmp) / 'download'
        run(['curl', '--fail', '--silent', '--show-error', '--location',
             '--retry', '3', '--connect-timeout', '30', '--max-time', '600',
             '--output', str(payload), source['url']], check=True)

        if 'archive_member' in source:
            unpacked = Path(tmp) / 'unpacked'
            with ZipFile(payload) as archive, archive.open(source['archive_member']) as member, unpacked.open('wb') as file:
                copyfileobj(member, file)
            payload = unpacked

        verify(payload, source['sha256'])
        payload.rename(destination)
    return 'downloaded and verified'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=sorted(SOURCES), default=list(SOURCES))
    parser.add_argument('--root', type=Path, default=ROOT, help='Directory for reading or storing inputs')
    parser.add_argument('--check-only', action='store_true', help='Verify files already on disk without downloading')
    args = parser.parse_args()
    for name in args.datasets:
        try:
            status = fetch(SOURCES[name], args.root, args.check_only)
        except (OSError, CalledProcessError, ValueError, BadZipFile, KeyError) as error:
            parser.exit(1, f'{name}: {error}\nDownload source: {SOURCES[name]["url"]}\n')
        print(f'{name}: {status}', flush=True)


if __name__ == '__main__':
    main()
