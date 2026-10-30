#!/usr/bin/env python3
"""Download the original annotated TRIP data and verify its recorded SHA256."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = 'https://raw.githubusercontent.com/sled-group/Verifiable-Coherent-NLU/main/all_data/www_2s_new.json'
EXPECTED_SHA256 = 'de38580617e0d9ecd7d2414bb979b781ee299c96f1281138c9614f23cddb297b'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def download(destination, timeout=60):
    destination = Path(destination)
    if destination.exists():
        if destination.is_file() and sha256(destination) == EXPECTED_SHA256:
            return 'reused'
        raise FileExistsError(f'{destination} already exists with different contents; it was not overwritten. '
                              'Choose another --output path or move the existing file yourself.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.trip_download_', delete=False) as handle:
            temporary = Path(handle.name)
            request = urllib.request.Request(DATA_URL, headers={'User-Agent': 'TRIP-course-reproduction/1.0'})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                while block := response.read(1024 * 1024):
                    handle.write(block)
        actual = sha256(temporary)
        if actual != EXPECTED_SHA256:
            raise ValueError(f'Download SHA256 mismatch: expected {EXPECTED_SHA256}, received {actual}. '
                             'No dataset was installed; check the upstream version or network response.')
        # Linking is atomic and refuses to replace a destination created while
        # the download was in progress. The temporary file is on the same disk.
        os.link(temporary, destination)
        return 'downloaded'
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'data/orig/www_2s_new.json',
                        help='Destination file (default: data/orig/www_2s_new.json). Existing different files are preserved.')
    parser.add_argument('--timeout', type=float, default=60, help='Network operation timeout in seconds (default: 60).')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    try:
        status = download(args.output, args.timeout)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Download failed: {exc}\n')
    print(f'{status}: {args.output}\nSHA256: {EXPECTED_SHA256}')


if __name__ == '__main__':
    main()
