"""Run the fixed SIFT 100K layout experiment from the SIFT1M archive."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import struct
import subprocess
import sys
import tarfile
import tempfile

ARCHIVE = '92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a'
ARMS = ['HashOriginal', 'HashB8W2', 'PackedOriginal', 'PackedB8W2']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def matrix(data, ids):
    result = bytearray(struct.pack('<QQ', len(ids), 128))
    for i in ids:
        offset = i * 516
        if struct.unpack_from('<I', data, offset)[0] != 128:
            raise ValueError('bad fvecs dimension')
        result.extend(data[offset+4:offset+516])
    return result


def prepare(archive, tmp):
    if digest(archive.read_bytes()) != ARCHIVE:
        raise ValueError('unexpected SIFT archive')
    ids = random.Random(42).sample(range(1000000), 100000)
    with tarfile.open(archive, 'r:gz') as tar:
        for name, count, selection in [('base', 1000000, ids), ('query', 10000, range(1100))]:
            member = tar.getmember(f'sift/sift_{name}.fvecs')
            if not member.isfile() or member.size != count * 516:
                raise ValueError(name)
            data = tar.extractfile(member).read()
            if name == 'base':
                (tmp/'data.f32le').write_bytes(matrix(data, selection))
            else:
                return matrix(data, range(100)), matrix(data, range(100, 1100))


def run(binary, tmp, out, seed, first, ef, calibration=False):
    q = 100 if calibration else 1000
    stem = 'calibration' if calibration else f's{seed}-p{first}'
    env = {k: v for k, v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
    env.update(HNSW_BATCH_INPUT_DIR=str(tmp), HNSW_BATCH_INSERTION_SEED=str(seed))
    env['HNSW_BATCH_CALIBRATE' if calibration else 'HNSW_BATCH_PACKED'] = '1'
    result = subprocess.run([binary, '100000', '128', str(q), str(ef), '10', '42',
                             str(first % 4), '10'], env=env, capture_output=True, text=True)
    (out/f'{stem}.csv').write_text(result.stdout)
    order, _, checks = result.stderr.partition('\n')
    (out/f'{stem}.log').write_text(digest(order.encode()) + '\n' + checks)
    result.check_returncode()
    rows = list(csv.DictReader(result.stdout.splitlines()))
    if calibration:
        return next(int(r['ef']) for r in rows if int(r['hits']) >= 970)
    if ('PACKED_VERIFIED,' not in checks or 'BATCH_VERIFIED,1000,' not in checks
            or sorted(r['variant'] for r in rows) != sorted(ARMS)
            or len({r['recall'] for r in rows}) != 1):
        raise ValueError(stem)
    print(stem, rows[0]['recall'], flush=True)


def main(archive, out):
    out.mkdir(parents=True, exist_ok=False)
    build = subprocess.check_output(['cargo', 'bench', '--locked', '--offline', '--bench',
                                     'batch_staging', '--no-run', '--message-format=json'], text=True)
    binary = next(Path(a['executable']) for a in map(json.loads, build.splitlines())
                  if a.get('executable') and a['target']['name'] == 'batch_staging')
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        calibration, test = prepare(archive, tmp)
        sources = [Path('Cargo.toml'), Path('Cargo.lock'), Path('scripts/sift100k.py')]
        for folder in ['src', 'benches', 'research']:
            sources.extend(sorted(Path(folder).rglob('*.rs')))
        meta = dict(platform=platform.platform(), python=sys.version, archive=ARCHIVE,
                    rustc=subprocess.check_output(['rustc', '-Vv'], text=True),
                    binary=digest(binary.read_bytes()), data=digest((tmp/'data.f32le').read_bytes()),
                    calibration=digest(calibration), test=digest(test),
                    sources={str(p): digest(p.read_bytes()) for p in sources})
        (out/'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
        (tmp/'test.f32le').write_bytes(calibration)
        ef = run(binary, tmp, out, 11, 0, 128, True)
        print('ef', ef, flush=True)
        (tmp/'test.f32le').write_bytes(test)
        for process in range(5):
            for i, seed in enumerate([11, 22, 33]):
                run(binary, tmp, out, seed, process + i, ef)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
