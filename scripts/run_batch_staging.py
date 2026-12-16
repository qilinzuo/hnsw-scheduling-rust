#!/usr/bin/env python3
"""Four-arm B-only pilot on one immutable graph per process; optional existing mperf."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import struct
import tempfile
from prepare_siftsmall import FILES

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pmu',action='store_true')
    parser.add_argument('--l1-misses',action='store_true',help='add retired-load L1D misses; requires --pmu and platform event support')
    parser.add_argument('--mperf',type=Path,default=Path('/tmp/hnsw-mperf-check/mperf-stat'))
    parser.add_argument('--seed',type=int,default=42,help='synthetic data/query seed; SIFT only accepts 42')
    parser.add_argument('--insertion-seed',type=int,help='deterministic insertion shuffle seed; default forward order')
    parser.add_argument('--top-k',type=int,default=10,help='positive output size, no larger than dataset size')
    parser.add_argument('--size',type=int,help='synthetic record count (default 8192)')
    parser.add_argument('--query-seed',type=int,help='synthetic query RNG seed independent of record count')
    parser.add_argument('--dimension',type=int,default=64)
    parser.add_argument('--ef',type=int,default=512)
    parser.add_argument('--sift',type=Path,help='validated SIFT small directory; use all 100 queries')
    parser.add_argument('--interleave',action='store_true',help='fixed B8: old staging plus one gather kernel at W1/W2/W4')
    parser.add_argument('--specialize',action='store_true',help='B8 / old W4 / fixed W2 / fixed W4')
    parser.add_argument('--calibrate',action='store_true',help='measure synthetic recall across a fixed ef grid')
    parser.add_argument('--calibration-recall-percent',type=int,help='minimum calibration recall as an integer percentage (default 95)')
    parser.add_argument('--packed',action='store_true',help='hash and packed layouts crossed with original and B8W2')
    parser.add_argument('--dense-schedule',action='store_true',help='dense visited: original / B8 scalar staging / gathered W1 / fixed pair W2')
    parser.add_argument('--visited-control',action='store_true',help='hash/dense visited crossed with original/B8W2')
    parser.add_argument('--factorial',action='store_true',help='fixed kernel: B4/B8 crossed with W2/W4')
    parser.add_argument('--runtime-output',action='store_true',help='shared runtime B8W2 output selection entry')
    parser.add_argument('--runtime-null',action='store_true',help='two labels, both shared runtime full sort')
    parser.add_argument('--output-select',action='store_true',help='fixed B8W2: full output sort versus query-only top-k selection')
    parser.add_argument('--prefetch',action='store_true',help='B8W2: no hint versus next-group read hint')
    args=parser.parse_args()
    if args.l1_misses and not args.pmu:parser.error('--l1-misses requires --pmu')
    events=['cycles','instructions']+(['L1D_CACHE_MISS_LD_NONSPEC'] if args.l1_misses else [])
    if not 0<=args.seed<=2**64-1:parser.error('seed must be an unsigned 64-bit integer')
    if args.insertion_seed is not None and not 0<=args.insertion_seed<=2**64-1:parser.error('insertion seed must be an unsigned 64-bit integer')
    if args.sift and args.seed!=42:parser.error('SIFT inputs do not use a synthetic seed; only the default 42 is accepted')
    if args.sift and (args.size is not None or args.query_seed is not None):parser.error('--size and --query-seed require synthetic input')
    if args.query_seed is not None and (not 0<=args.query_seed<=2**64-1 or args.query_seed==args.seed):parser.error('query seed must be an unsigned 64-bit integer distinct from the data seed')
    n=10000 if args.sift else (8192 if args.size is None else args.size)
    if n<10:parser.error('dataset size must be at least 10')
    if not 1<=args.top_k<=n:parser.error('top-k must be positive and no larger than dataset size')
    profiles={
        'batch':{'arms':['original','B1','B4','B8'],'reference':'original','b':[1,4,8],'w':1,'p':0,'env':None},
        'interleave':{'arms':['B8','W1','W2','W4'],'reference':'W1','b':8,'w':[1,2,4],'p':0,'env':'HNSW_BATCH_INTERLEAVE'},
        'specialize':{'arms':['B8','W4','Fixed2','Fixed4'],'reference':'W4','b':8,'w':[2,4],'p':0,'env':'HNSW_BATCH_SPECIALIZED'},
        'packed':{'arms':['HashOriginal','HashB8W2','PackedOriginal','PackedB8W2'],'reference':'HashOriginal','b':[0,8],'w':[0,2],'p':0,'env':'HNSW_BATCH_PACKED'},
        'dense_schedule':{'arms':['DenseOriginal','DenseStageB8','DenseGatherW1','DensePairW2'],'reference':'DenseOriginal','b':[0,8],'w':[0,1,2],'p':0,'env':'HNSW_BATCH_DENSE_SCHEDULE'},
        'visited_control':{'arms':['HashOriginal','DenseOriginal','HashB8W2','DenseB8W2'],'reference':'HashOriginal','b':[0,8],'w':[0,2],'p':0,'env':'HNSW_BATCH_VISITED_CONTROL'},
        'factorial':{'arms':['B4W2','B4W4','B8W2','B8W4'],'reference':'B8W2','b':[4,8],'w':[2,4],'p':0,'env':'HNSW_BATCH_FACTORIAL'},
        'runtime_output':{'arms':['RuntimeFull','RuntimeSelect'],'reference':'RuntimeFull','b':8,'w':2,'p':0,'env':'HNSW_BATCH_RUNTIME_OUTPUT'},
        'runtime_null':{'arms':['NullFullA','NullFullB'],'reference':'NullFullA','b':8,'w':2,'p':0,'env':'HNSW_BATCH_RUNTIME_NULL'},
        'output_select':{'arms':['FullSort','SelectTopK'],'reference':'FullSort','b':8,'w':2,'p':0,'env':'HNSW_BATCH_OUTPUT_SELECT'},
        'prefetch':{'arms':['P0','P1'],'reference':'P0','b':8,'w':2,'p':[0,1],'env':'HNSW_BATCH_PREFETCH'},
    }
    selected=[name for name in profiles if name!='batch' and getattr(args,name)]
    if len(selected)>1:parser.error('choose only one experiment mode')
    mode=selected[0] if selected else 'batch'
    if args.calibrate and (mode!='batch' or args.pmu or args.sift or args.query_seed is None):
        parser.error('--calibrate requires a synthetic --query-seed and runs without a timing mode or PMU')
    if args.calibration_recall_percent is not None and (
        not args.calibrate or not 1<=args.calibration_recall_percent<=100
    ):
        parser.error('--calibration-recall-percent requires --calibrate and a value from 1 to 100')
    calibration_percent=args.calibration_recall_percent or 95
    profile=profiles[mode]
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):parser.error('output must be empty')
    if args.packed and args.pmu:parser.error('packed protocol uses ordinary timing only')
    if args.pmu and not args.mperf.is_file():parser.error('mperf missing')
    if min(args.dimension,args.ef)<1:parser.error('positive dimension and ef required')
    d,q,repeats=args.dimension,256,8
    temporary=None
    input_directory=None
    input_metadata={}
    if args.sift:
        for name,digest in FILES.items():
            if sha(args.sift/name)!=digest:parser.error('SIFT hash mismatch: '+name)
        temporary=tempfile.TemporaryDirectory(prefix='hnsw-batch-sift-')
        input_directory=Path(temporary.name)
        for source,name,count in [('siftsmall_base.fvecs','data.f32le',10000),('siftsmall_query.fvecs','test.f32le',100)]:
            data=(args.sift/source).read_bytes()
            stride=4+128*4
            if len(data)!=count*stride or any(struct.unpack_from('<I',data,i*stride)[0]!=128 for i in range(count)):
                parser.error('SIFT shape mismatch')
            payload=b''.join(data[i*stride+4:(i+1)*stride] for i in range(count))
            (input_directory/name).write_bytes(struct.pack('<QQ',count,128)+payload)
        d,q,repeats=128,100,32
        input_metadata={'original_file_sha256':FILES,'matrix_sha256':{p.name:sha(p) for p in input_directory.iterdir()},'queries':'all 100 official queries in original order; no calibration or parameter selection in this experiment'}
    sources=[ROOT/'Cargo.toml',ROOT/'Cargo.lock',Path(__file__).resolve(),ROOT/'scripts/prepare_siftsmall.py']
    for folder in ['src','benches','research']:sources.extend(sorted((ROOT/folder).rglob('*.rs')))
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
    build=subprocess.run(['cargo','bench','--locked','--offline','--bench','batch_staging','--no-run','--message-format=json'],cwd=ROOT,capture_output=True,text=True,check=True)
    artifacts=[json.loads(line) for line in build.stdout.splitlines() if line.startswith('{')]
    binary=next(a['executable'] for a in artifacts if a.get('target',{}).get('name')=='batch_staging' and a.get('executable'))
    metadata={'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'sources_sha256':hashes,'binary_sha256':sha(Path(binary)),
              'rustc':subprocess.check_output(['rustc','-Vv'],text=True),'pmu':args.pmu,
              'workload':{'dataset':'siftsmall' if args.sift else 'uniform','n':n,'dimension':d,'queries':q,'ef':args.ef,'repeats':repeats,'seed':args.seed,'query_seed':args.query_seed,'top_k':args.top_k,'m':16,'ef_construction':64,'max_level':6,'p':profile['p'],'b':profile['b'],'w':profile['w']},
              'inputs':input_metadata,'mode':mode,'interleave':args.interleave,'specialize':args.specialize,'factorial':args.factorial,'prefetch':args.prefetch,'ratio_reference':profile['reference'],
              'visited_control':args.visited_control,'dense_schedule':args.dense_schedule,'dense_visited_slots':n if args.packed or args.visited_control or args.dense_schedule else None,
              'output_select':args.output_select,'runtime_output':args.runtime_output,'runtime_null':args.runtime_null,
              'scope':'same graph and same reused workspace within each process; batch time includes result drop and optional counter reads; not P50'}
    if args.packed:
        metadata['packed_preparation']=[]
    if args.dense_schedule:
        metadata['dense_schedule_protocol']={'arms':{'DenseOriginal':'B0 original immediate scoring/admission','DenseStageB8':'B8 scalar scoring then adjacency-order admission','DenseGatherW1':'B8 gathered vector references, scalar L2','DensePairW2':'B8 gathered references, fixed pair L2'},
            'visited':'same preallocated generation marks and safe hash fallback',
            'equality_exclusions':['visited_capacity','visited_capacity_growths'],
            'primary_contrasts':['DenseStageB8/DenseOriginal','DenseGatherW1/DenseStageB8','DensePairW2/DenseGatherW1','DensePairW2/DenseOriginal'],
            'invariants':'same graph/query/workspace; all result bits and other QueryStats equal; full output sort; no prefetch',
            'limitation':'implementation-path effects, not precise microarchitectural attribution; all arms compiled in one binary'}
    if args.visited_control:
        metadata['visited_control_protocol']={'dense':'u32 generation marks for IDs 0..N; hash fallback outside range; allocation before verification and timing; wrap clears marks',
            'equality_exclusions':['visited_capacity','visited_capacity_growths'],
            'invariants':'all result IDs/FP32 score bits and all other QueryStats equal; full output sort; default construction unchanged',
            'primary_contrasts':['HashB8W2/HashOriginal','DenseB8W2/DenseOriginal','DenseOriginal/HashOriginal'],
            'limitation':'only visited storage strengthened; records and adjacency remain hash-based; compile-time arms may differ in code generation'}
    if args.pmu:
        metadata['events']=events
        metadata['mperf_sha256']=sha(args.mperf)
        metadata['mperf_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.mperf.resolve().parent,text=True).strip()
    metadata['insertion_order']={'algorithm':'forward' if args.insertion_seed is None else 'reverse Fisher-Yates; LCG multiplier 6364136223846793005 increment 1; initial state seed XOR 0x9e3779b97f4a7c15; modulo i+1','seed':args.insertion_seed,'hash_encoding':'concatenated little-endian u64 IDs'}
    collected=[];pairs=[]
    for run in range(1 if args.calibrate else 4):
        command=[binary,*map(str,[n,d,q,args.ef,repeats,args.seed,run,args.top_k])]
        env=dict(os.environ);env.pop('HNSW_BATCH_PMU',None);env.pop('HNSW_BATCH_INPUT_DIR',None);env.pop('HNSW_BATCH_IOREPORT',None)
        for candidate in profiles.values():
            if candidate['env']:env.pop(candidate['env'],None)
        env.pop('HNSW_BATCH_INSERTION_SEED',None)
        env.pop('HNSW_BATCH_QUERY_SEED',None)
        env.pop('HNSW_BATCH_CALIBRATE',None)
        if args.calibrate:env['HNSW_BATCH_CALIBRATE']='1'
        query_environment=[]
        if args.query_seed is not None:
            env['HNSW_BATCH_QUERY_SEED']=str(args.query_seed)
            query_environment=['HNSW_BATCH_QUERY_SEED='+str(args.query_seed)]
        insertion_environment=[]
        if args.insertion_seed is not None:
            env['HNSW_BATCH_INSERTION_SEED']=str(args.insertion_seed)
            insertion_environment=['HNSW_BATCH_INSERTION_SEED='+str(args.insertion_seed)]
        mode_environment=[profile['env']+'=1'] if profile['env'] else []
        if profile['env']:env[profile['env']]='1'
        if input_directory:env['HNSW_BATCH_INPUT_DIR']=str(input_directory)
        if args.pmu:
            command=['sudo','-n',str(args.mperf.resolve()),'-v','-j',*[argument for event in events for argument in ['-e',event]],'--','/usr/bin/env','HNSW_BATCH_PMU=1',*mode_environment,*insertion_environment,*query_environment,*(['HNSW_BATCH_INPUT_DIR='+str(input_directory)] if input_directory else []),*command]
        try:result=subprocess.run(command,cwd=ROOT,env=env,text=True,capture_output=True,timeout=180)
        except (OSError,subprocess.TimeoutExpired) as error:raise SystemExit(str(error)) from error
        (args.output/f'run{run}.stdout').write_text(result.stdout)
        (args.output/f'run{run}.stderr').write_text(result.stderr)
        if result.returncode:raise SystemExit(result.stderr+'\nFor PMU, run sudo -v in your terminal and retry with an empty output directory.')
        if args.packed:
            preparations=re.findall(r'^PACKED_VERIFIED,([0-9]+),([0-9]+)$',result.stderr,re.MULTILINE)
            if len(preparations)!=1:raise ValueError('packed graph verification missing')
            conversion_ns,payload_bytes=map(int,preparations[0])
            metadata['packed_preparation'].append({'run':run,'conversion_ns':conversion_ns,'payload_bytes':payload_bytes})
        orders=re.findall(r'^INSERTION_ORDER,([0-9;]+)$',result.stderr,re.MULTILINE)
        if len(orders)!=1:raise ValueError('insertion order missing')
        ids=list(map(int,orders[0].split(';')))
        if sorted(ids)!=list(range(n)):raise ValueError('insertion IDs are not a permutation')
        expected_ids=list(range(n))
        if args.insertion_seed is not None:
            state=args.insertion_seed ^ 0x9e3779b97f4a7c15
            for i in range(n-1,0,-1):
                state=(state*6364136223846793005+1)&(2**64-1)
                j=state%(i+1)
                expected_ids[i],expected_ids[j]=expected_ids[j],expected_ids[i]
        if ids!=expected_ids:raise ValueError('insertion order differs from requested seed')
        digest=hashlib.sha256(b''.join(struct.pack('<Q',i) for i in ids)).hexdigest()
        previous=metadata['insertion_order'].setdefault('sha256',digest)
        if previous!=digest:raise ValueError('insertion order changed across processes')
        if args.calibrate:
            rows=[tuple(int(row[key]) for key in ('ef','hits','total'))
                  for row in csv.DictReader(io.StringIO(result.stdout))]
            if ([ef for ef,_,_ in rows] != [128,256,512,768,1024,1536,2048,3072,4096]
                    or any(total!=q*args.top_k or not 0<=hits<=total for _,hits,total in rows)):
                raise ValueError('invalid recall calibration evidence')
            if {str(p.relative_to(ROOT)):sha(p) for p in sources}!=hashes or sha(Path(binary))!=metadata['binary_sha256']:
                raise ValueError('source/binary changed')
            selected=next((ef for ef,hits,total in rows if hits*100>=calibration_percent*total),None)
            metadata.update(mode='calibration',target_recall=calibration_percent/100,selected_ef=selected)
            del metadata['workload']['ef'], metadata['workload']['repeats']
            (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
            print(f'Selected ef: {selected}' if selected is not None else 'Calibration target unmet')
            return
        verified=re.findall(rf'^BATCH_VERIFIED,{q},([0-9.]+)$',result.stderr,re.MULTILINE)
        if len(verified)!=1:raise ValueError('quality/work equality verification missing')
        lines=[line[len('BATCH,'):] for line in result.stdout.splitlines() if line.startswith('BATCH,')]
        rows=list(csv.DictReader(io.StringIO('\n'.join(lines))))
        expected=set(profile['arms'])
        if len(rows)!=len(expected) or {r['variant'] for r in rows}!=expected:raise ValueError('incomplete arms')
        mapping=[]
        if args.pmu:
            maps=re.findall(r'^Counter map: (.+)$',result.stderr,re.MULTILINE)
            if len(maps)!=1:raise ValueError('ambiguous event map')
            mapping=list(map(int,maps[0].split()))
            if len(mapping)!=len(events) or len(set(mapping))!=len(events):raise ValueError('invalid event map')
        for row in rows:
            actual=tuple(int(row[key]) for key in ['n','dimension','seed','ef_search','repeats','top_k'])
            if actual!=(n,d,args.seed,args.ef,repeats,args.top_k):raise ValueError('measured workload differs from requested configuration')
            if int(row['queries'])!=q*repeats or row['recall']!=verified[0] or float(row['batch_us_per_query'])<=0:raise ValueError('invalid result')
            row.update(run=run,cycles_per_query='na',instructions_per_query='na',ipc='na')
            if args.pmu:
                raw=list(map(int,row['counters'].split(';')))
                if any(i<0 or i>=len(raw) for i in mapping):raise ValueError('invalid counter slot')
                cycles,instructions=(raw[i] for i in mapping[:2])
                if min(cycles,instructions)<=0:raise ValueError('zero counters')
                row.update(cycles_per_query=cycles/(q*repeats),instructions_per_query=instructions/(q*repeats),ipc=instructions/cycles)
                if args.l1_misses:
                    misses=raw[mapping[2]]
                    if misses<=0:raise ValueError('zero L1 miss count; verify event support')
                    row['l1d_retired_load_misses_per_query']=misses/(q*repeats)
        reference=profile['reference']
        original=next(r for r in rows if r['variant']==reference)
        for row in rows:
            if row['variant']==reference:continue
            pair={'run':run,'variant':row['variant'],'batch_time_ratio':float(row['batch_us_per_query'])/float(original['batch_us_per_query'])}
            if args.pmu:
                for key in ['cycles_per_query','instructions_per_query']+(['l1d_retired_load_misses_per_query'] if args.l1_misses else []):pair[key+'_ratio']=row[key]/original[key]
            pairs.append(pair)
        collected.extend(rows)
        print('Completed process',run+1,'/4; recall',verified[0],flush=True)
    if len({r['recall'] for r in collected})!=1:raise ValueError('quality changed across processes')
    if {str(p.relative_to(ROOT)):sha(p) for p in sources}!=hashes or sha(Path(binary))!=metadata['binary_sha256']:raise ValueError('source/binary changed')
    if args.pmu and sha(args.mperf)!=metadata['mperf_sha256']:raise ValueError('mperf changed')
    for name,rows in [('summary.csv',collected),('paired.csv',pairs)]:
        with (args.output/name).open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if input_directory and {p.name:sha(p) for p in input_directory.iterdir()}!=input_metadata['matrix_sha256']:raise ValueError('inputs changed')
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if temporary:temporary.cleanup()


if __name__=='__main__':main()
