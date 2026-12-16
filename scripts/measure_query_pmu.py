#!/usr/bin/env python3
"""One workload, two batch lengths, only cycles/instructions. Requires sudo credentials."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mperf', type=Path, default=Path('/tmp/hnsw-mperf-check/mperf-stat'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', action='store_true', help='compare fresh/reused on the same graph')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('output directory must be empty')
    if not args.mperf.is_file():
        parser.error('mperf binary missing')
    build = subprocess.run(['cargo','bench','--locked','--offline','--bench','baseline','--no-run','--message-format=json'],cwd=ROOT,capture_output=True,text=True,check=True)
    artifacts = [json.loads(line) for line in build.stdout.splitlines() if line.startswith('{')]
    binary = next(a['executable'] for a in artifacts if a.get('target',{}).get('name')=='baseline' and a.get('executable'))
    sources = [ROOT/'Cargo.toml',ROOT/'Cargo.lock',ROOT/'benches/baseline.rs',ROOT/'research/thread_counters.rs',Path(__file__).resolve(),*sorted((ROOT/'src').glob('*.rs'))]
    source_hashes = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    metadata = {'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                'source_sha256':source_hashes,'binary_sha256':sha(Path(binary)),'mperf_sha256':sha(args.mperf),
                'mperf_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.mperf.resolve().parent,text=True).strip(),
                'events':['cycles','instructions'],'workload':{'n':8192,'dimension':64,'queries':256,'ef':512,'k':10,'seed':42,'m':16,'ef_construction':64,'workspace':'fresh/reused' if args.compare else 'reused'},
                'scope':'current-thread snapshot delta; query loop and result destruction included; mperf whole-process PET totals excluded',
                'compare':args.compare,'rustc':subprocess.check_output(['rustc','-Vv'],text=True)}
    rows = []
    for run in range(3):
        for repeats in ([8,16] if run%2==0 else [16,8]):
            command=['sudo','-n',str(args.mperf.resolve()),'-v','-j','-e','cycles','-e','instructions','--',binary,
                     *map(str,[8192,64,256,512,10,repeats,42,16,64])]
            env=dict(os.environ,HNSW_PMU_REGION='1',HNSW_WORKSPACE='reused')
            # sudo may remove environment variables. Supply only these two
            # experiment switches explicitly to the measured executable.
            position=command.index('--')+1
            command[position:position]=['/usr/bin/env','HNSW_PMU_REGION=1','HNSW_WORKSPACE=reused']
            if args.compare:
                command[position+1:position+1]=['HNSW_PMU_COMPARE=1', 'HNSW_PMU_FIRST='+('fresh' if (run+repeats//8)%2==0 else 'reused')]
            try:
                result=subprocess.run(command,cwd=ROOT,env=env,text=True,capture_output=True,timeout=120)
            except (OSError, subprocess.TimeoutExpired) as error:
                raise SystemExit(f"Collection could not start/finish: {error}") from error
            name=f'run{run}-repeats{repeats}'
            (args.output/(name+'.stdout')).write_text(result.stdout)
            (args.output/(name+'.stderr')).write_text(result.stderr)
            if result.returncode:
                raise SystemExit('Collection failed: '+result.stderr.strip()+'\nRun sudo -v in your terminal, then retry with an empty output directory.')
            lines=[line[len('PMU_REGION,'):] for line in result.stdout.splitlines() if line.startswith('PMU_REGION,')]
            regions=list(csv.DictReader(io.StringIO('\n'.join(lines))))
            maps=re.findall(r'^Counter map: (.+)$',result.stderr,re.MULTILINE)
            expected={'fresh','reused'} if args.compare else {'reused'}
            if len(regions)!=len(expected) or {r['workspace'] for r in regions}!=expected or len(maps)!=1:
                raise ValueError('missing region, mode or ambiguous event mapping')
            if args.compare and 'PMU_COMPARE_VERIFIED,256' not in result.stderr.splitlines():
                raise ValueError('same-graph result equivalence not verified')
            indices=list(map(int,maps[0].split()))
            for region in regions:
                raw=list(map(int,region['counters'].split(';')))
                if len(indices)!=2 or len(set(indices))!=2 or any(i<0 or i>=len(raw) for i in indices):
                    raise ValueError('invalid counter map')
                cycles,instructions=(raw[i] for i in indices)
                count=int(region['queries'])
                if min(cycles,instructions)<=0 or count!=256*repeats:
                    raise ValueError('zero/invalid region counters or query count')
                row={'run':run,'repeats':repeats,'queries':count,'recall':region['recall'],
                     'workspace':region['workspace'],'cycles':cycles,'instructions':instructions,
                     'cycles_per_query':cycles/count,'instructions_per_query':instructions/count,'ipc':instructions/cycles}
                if args.compare:
                    seconds=float(region['batch_seconds'])
                    if seconds<=0: raise ValueError('invalid batch duration')
                    row['batch_seconds']=seconds
                    row['batch_us_per_query']=seconds*1e6/count
                rows.append(row)
                print(name,rows[-1],flush=True)
    if {str(p.relative_to(ROOT)):sha(p) for p in sources}!=source_hashes:
        raise ValueError('source changed during collection')
    if sha(Path(binary))!=metadata['binary_sha256'] or sha(args.mperf)!=metadata['mperf_sha256']:
        raise ValueError('binary changed during collection')
    if len({r['recall'] for r in rows})!=1:
        raise ValueError('quality changed across runs')
    metadata['length_check']={}
    for mode in (['fresh','reused'] if args.compare else ['reused']):
        group=[r for r in rows if r['workspace']==mode]
        metadata['length_check'][mode]={}
        for key in ['cycles','instructions']:
            short=statistics.median(r[key] for r in group if r['repeats']==8)
            long=statistics.median(r[key] for r in group if r['repeats']==16)
            metadata['length_check'][mode][key+'_ratio_16_over_8']=long/short
    if args.compare:
        pairs=[]
        for run in range(3):
            for repeats in [8,16]:
                pair={r['workspace']:r for r in rows if r['run']==run and r['repeats']==repeats}
                pairs.append({'run':run,'repeats':repeats,**{
                    'reused_over_fresh_'+key:pair['reused'][key]/pair['fresh'][key]
                    for key in ['cycles_per_query','instructions_per_query','batch_us_per_query']}})
        with (args.output/'paired.csv').open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    with (args.output/'summary.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Batch doubling ratios (inspect before interpreting):',metadata['length_check'])


if __name__=='__main__':
    main()
