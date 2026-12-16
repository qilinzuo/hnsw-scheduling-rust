#!/usr/bin/env python3
"""Quality-target comparison using identical binary inputs and Rust exact truth."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import struct
import subprocess
from prepare_siftsmall import FILES

ROOT = Path(__file__).resolve().parents[1]
MASK = (1 << 64) - 1
DOMAINS = {'data': 0xd1b54a32d192ed03, 'calibration': 0x94d049bb133111eb, 'test': 0xbf58476d1ce4e5b9}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic(rows, dimension, seed, name):
    result = bytearray(struct.pack('<QQ', rows, dimension))
    for row in range(rows):
        for axis in range(dimension):
            value = (seed + DOMAINS[name] + row * 0x9e3779b97f4a7c15 + axis * 0xd6e8feb86659fd93) & MASK
            value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & MASK
            value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & MASK
            value ^= value >> 31
            result.extend(struct.pack('<f', (value >> 40) / 8388608 - 1))
    return result


def fvecs(path):
    data = path.read_bytes()
    dimension = struct.unpack_from('<I', data)[0]
    stride = 4 + dimension * 4
    if not dimension or len(data) % stride:
        raise ValueError('invalid fvecs length')
    rows = []
    for offset in range(0, len(data), stride):
        if struct.unpack_from('<I', data, offset)[0] != dimension:
            raise ValueError('inconsistent fvecs dimension')
        rows.append(data[offset+4:offset+stride])
    return dimension, rows


def parse(stdout, tag):
    lines = [line[len(tag)+1:] for line in stdout.splitlines() if line.startswith(tag+',')]
    rows = list(csv.DictReader(io.StringIO('\n'.join(lines))))
    if not rows:
        raise ValueError('missing '+tag)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hnswlib', type=Path, required=True, help='directory containing hnswlib/hnswlib.h')
    parser.add_argument('--inputs', type=Path, required=True, help='empty external input directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sift', type=Path)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--sift-only', action='store_true')
    parser.add_argument('--runs', type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('positive runs required')
    if ROOT == args.inputs.resolve() or ROOT in args.inputs.resolve().parents:
        parser.error('raw inputs must be outside repository')
    for directory in [args.inputs, args.output]:
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            parser.error('directories must be empty: '+str(directory))
    sources = [ROOT/'Cargo.toml', ROOT/'Cargo.lock', Path(__file__).resolve(), ROOT/'scripts/prepare_siftsmall.py']
    for folder, pattern in [('src','*.rs'), ('benches','*.rs'), ('research','*.rs'), ('research','*.cpp')]:
        sources.extend(sorted((ROOT/folder).glob(pattern)))
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in sources}
    headers = {str(p.relative_to(args.hnswlib)):digest(p) for p in sorted((args.hnswlib/'hnswlib').glob('*.h'))}
    if not headers:
        parser.error('hnswlib headers missing')
    cpp = args.inputs.resolve()/'hnswlib-compare'
    compile_command = ['clang++','-std=c++17','-O3','-ffp-contract=off','-I',str(args.hnswlib.resolve()),str(ROOT/'research/hnswlib_compare.cpp'),'-o',str(cpp)]
    subprocess.run(compile_command, check=True)
    build = subprocess.run(['cargo','bench','--locked','--offline','--bench','rq1_scaling','--no-run','--message-format=json'],cwd=ROOT,text=True,capture_output=True,check=True)
    artifacts = [json.loads(line) for line in build.stdout.splitlines() if line.startswith('{')]
    rust = next(a['executable'] for a in artifacts if a.get('target',{}).get('name')=='rq1_scaling' and a.get('executable'))
    metadata = {'baseline_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                'source_sha256':hashes,'hnswlib_header_sha256':headers,'compiler_command':compile_command,
                'clang':subprocess.check_output(['clang++','--version'],text=True),
                'rustc':subprocess.check_output(['rustc','-Vv'],text=True),'platform':platform.platform(),
                'quick':args.quick,'runs':args.runs,'inputs':{},'process_order':[],
                'scope':'single-threaded, squared L2, M16/efConstruction64, Rust max_level6 with ID-derived levels / hnswlib random_seed6; different implementations/topologies, not scheduling ablation'}
    cells = [(2048,64),(8192,64),(32768,64),(8192,16),(8192,128)]
    workloads = [('uniform',n,d,seed,256,1024) for n,d in cells for seed in [7,42]]
    if args.quick:
        workloads = [('uniform',64,8,42,16,32)]
    if args.sift_only:
        if not args.sift: parser.error('--sift-only requires --sift')
        workloads=[]
    if args.sift:
        for name, expected in FILES.items():
            if digest(args.sift/name)!=expected:
                raise ValueError('SIFT hash mismatch: '+name)
        d, base = fvecs(args.sift/'siftsmall_base.fvecs')
        query_d, queries = fvecs(args.sift/'siftsmall_query.fvecs')
        if (len(base),d,len(queries),query_d)!=(10000,128,100,128):
            raise ValueError('unexpected SIFT shape')
        order=list(range(100));random.Random(42).shuffle(order)
        metadata['sift']={'file_sha256':FILES,'calibration_indices':order[:50],'test_indices':order[50:],
                          'caveat':'held out within this experiment; these public queries were used in earlier project quality audits'}
        workloads.append(('siftsmall',10000,128,42,50,50))
    collected={tag:[] for tag in ['RQ1_CAL','RQ1_LAT','RQ1_TARGET','EXT_CAL','EXT_TARGET']}
    comparisons=[]
    stable={}
    for dataset,n,d,seed,cal_count,test_count in workloads:
        key=f'{dataset}-n{n}-d{d}-s{seed}'
        directory=args.inputs/key;directory.mkdir()
        if dataset=='uniform':
            for name,count in [('data',n),('calibration',cal_count),('test',test_count)]:
                (directory/(name+'.f32le')).write_bytes(synthetic(count,d,seed,name))
        else:
            for name,selected in [('data',base),('calibration',[queries[i] for i in order[:50]]),('test',[queries[i] for i in order[50:]])]:
                (directory/(name+'.f32le')).write_bytes(struct.pack('<QQ',len(selected),d)+b''.join(selected))
        # Prepare shared exact truth with Rust. This untimed process is excluded from the results.
        command=[rust,*map(str,[n,d,cal_count,test_count,1,seed,16,64])]
        environment=dict(os.environ,HNSW_RQ1_LOAD_DIR=str(directory.resolve()),HNSW_RQ1_INPUT_DIR=str(directory.resolve()))
        prepared=subprocess.run(command,cwd=ROOT,env=environment,text=True,capture_output=True,check=True,timeout=600)
        (args.output/(key+'-prepare.txt')).write_text(prepared.stdout)
        input_hashes={p.name:digest(p) for p in sorted(directory.iterdir())}
        metadata['inputs'][key]={'sha256':input_hashes,'n':n,'dimension':d,'seed':seed,'calibration_queries':cal_count,'test_queries':test_count}
        repeats=2 if args.quick else 6
        for run in range(args.runs):
            common={'dataset':dataset,'n':n,'dimension':d,'seed':seed,'run':run}
            results={}
            variants=['rust','hnswlib'] if (run+seed)%2==0 else ['hnswlib','rust']
            metadata['process_order'].append(dict(common,order=variants))
            for variant in variants:
                cmd=[rust,*map(str,[n,d,cal_count,test_count,repeats,seed,16,64])] if variant=='rust' else [str(cpp),str(directory.resolve()),str(repeats),str(run)]
                env=dict(os.environ,HNSW_RQ1_LOAD_DIR=str(directory.resolve()),HNSW_RQ1_FIRST=str(run))
                env.pop('HNSW_RQ1_INPUT_DIR',None)
                result=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True,check=True,timeout=600)
                (args.output/f'{key}-r{run}-{variant}.txt').write_text(result.stdout)
                tags=['RQ1_CAL','RQ1_LAT','RQ1_TARGET'] if variant=='rust' else ['EXT_CAL','EXT_TARGET']
                for tag in tags:
                    rows=parse(result.stdout,tag)
                    collected[tag].extend(dict(common,**{k:v for k,v in row.items() if k not in common}) for row in rows)
                    if tag.endswith('TARGET'):
                        if len(rows)!=2: raise ValueError('expected two targets')
                        results[variant]={float(row['target']):row for row in rows}
                        for row in rows:
                            observation=tuple(row[k] for k in ['selected_ef','test_recall','status'])
                            identity=(key,variant,float(row['target']))
                            if stable.setdefault(identity,observation)!=observation: raise ValueError('quality changed across repeats')
                print(f'{key} run={run+1}/{args.runs} {variant} complete',flush=True)
            for target in [.95,.99]:
                left,right=results['rust'][target],results['hnswlib'][target]
                qualified=left['status']==right['status']=='qualified'
                comparisons.append(dict(common,target=target,rust_status=left['status'],hnswlib_status=right['status'],
                    rust_ef=left['selected_ef'],hnswlib_ef=right['selected_ef'],rust_recall=left['test_recall'],hnswlib_recall=right['test_recall'],
                    rust_p50_us=left['hnsw_p50_us'],hnswlib_p50_us=right['p50_us'],dense_p50_us=left['dense_p50_us'],
                    rust_over_hnswlib_p50_ratio=float(left['hnsw_p50_us'])/float(right['p50_us']) if qualified else 'na',
                    dense_over_hnswlib_p50_ratio=float(left['dense_p50_us'])/float(right['p50_us']) if right['status']=='qualified' else 'na'))
            if {p.name:digest(p) for p in directory.iterdir()}!=input_hashes: raise ValueError('inputs changed')
    for name,rows in [(tag.lower()+'.csv',rows) for tag,rows in collected.items()]+[('comparison.csv',comparisons)]:
        with (args.output/name).open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if {str(p.relative_to(ROOT)):digest(p) for p in sources}!=hashes: raise ValueError('sources changed during experiment')
    if {str(p.relative_to(args.hnswlib)):digest(p) for p in sorted((args.hnswlib/'hnswlib').glob('*.h'))}!=headers: raise ValueError('external headers changed')
    metadata['binary_sha256']={'rust':digest(Path(rust)),'hnswlib':digest(cpp)}
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    main()
