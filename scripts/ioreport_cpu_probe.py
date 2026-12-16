#!/usr/bin/env python3
"""Read three CPU-cluster DCS byte intervals; capability probe, not per-process bandwidth.

Private API declarations checked against SiliconScope ktop_ioreport.h; no implementation imported.
"""
import argparse,hashlib,platform,subprocess,select,tempfile,os
import ctypes as c,json,time
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
mode=parser.add_mutually_exclusive_group()
mode.add_argument('--stream',type=Path,help='controlled stream_memory executable; idle/read/idle windows')
mode.add_argument('--hnsw',type=Path,help='batch_staging executable; fixed B8W2 query-window pilot')
parser.add_argument('--paired-background',action='store_true',help='HNSW only: three alternating approximately 2s background/query pairs')
parser.add_argument('--pair-first',type=int,choices=[0,1],default=0,help='paired mode first order: 0 background first, 1 query first')
args=parser.parse_args()
if args.paired_background and not args.hnsw:parser.error('--paired-background requires --hnsw')
if args.pair_first and not args.paired_background:parser.error('--pair-first requires --paired-background')
if platform.system()!='Darwin':parser.error('requires macOS IOReport')
if args.output.exists():parser.error('output file must not exist')
cf=c.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
io=c.CDLL('/usr/lib/libIOReport.dylib')
def fn(lib,name,args,result):
 f=getattr(lib,name);f.argtypes=args;f.restype=result;return f
ptr=c.c_void_p
string=fn(cf,'CFStringCreateWithCString',[ptr,c.c_char_p,c.c_uint32],ptr)
release=fn(cf,'CFRelease',[ptr],None)
lookup=fn(cf,'CFDictionaryGetValue',[ptr,ptr],ptr)
count=fn(cf,'CFArrayGetCount',[ptr],c.c_long)
at=fn(cf,'CFArrayGetValueAtIndex',[ptr,c.c_long],ptr)
text=fn(cf,'CFStringGetCString',[ptr,c.c_char_p,c.c_long,c.c_uint32],c.c_bool)
def to_text(value):
 if not value:return ''
 b=c.create_string_buffer(4096)
 if not text(value,b,len(b),0x08000100):raise RuntimeError('CF string conversion failed')
 return b.value.decode()
copy=fn(io,'IOReportCopyChannelsInGroup',[ptr,ptr,c.c_uint64,c.c_uint64,c.c_uint64],ptr)
subscribe=fn(io,'IOReportCreateSubscription',[ptr,ptr,c.POINTER(ptr),c.c_uint64,ptr],ptr)
sample=fn(io,'IOReportCreateSamples',[ptr,ptr,ptr],ptr)
delta=fn(io,'IOReportCreateSamplesDelta',[ptr,ptr,ptr],ptr)
name=fn(io,'IOReportChannelGetChannelName',[ptr],ptr)
unit=fn(io,'IOReportChannelGetUnitLabel',[ptr],ptr)
format_=fn(io,'IOReportChannelGetFormat',[ptr],c.c_int)
value=fn(io,'IOReportSimpleGetIntegerValue',[ptr,c.c_int],c.c_longlong)
group=string(None,b'AMC Stats',0x08000100);key=string(None,b'IOReportChannels',0x08000100)
channels=copy(group,None,0,0,0)
if not channels:raise SystemExit('AMC group absent')
actual=ptr();sub=subscribe(None,channels,c.byref(actual),0,None)
if not sub or not actual:raise SystemExit('AMC subscription unavailable')
expected={'PCPU DCS RD','PCPU DCS WR','ECPU DCS RD','ECPU DCS WR'}
def read_channels(snapshot):
 array=lookup(snapshot,key)
 if not array:raise RuntimeError('missing channels array')
 found={}
 for j in range(count(array)):
  channel=at(array,j);label=to_text(name(channel))
  if label in expected:
   u=to_text(unit(channel));fmt=format_(channel);v=value(channel,0)
   if u!='B' or fmt!=1 or v<0:raise RuntimeError(f'invalid channel: {label} {u} {fmt} {v}')
   if label in found:raise RuntimeError('duplicate channel')
   found[label]={'unit':u,'format':fmt,'bytes':v}
 if set(found)!=expected:raise RuntimeError('expected CPU channels missing')
 return found
def line_with_timeout(worker):
 if not select.select([worker.stdout],[],[],15)[0]:raise RuntimeError('stream worker timeout')
 line=worker.stdout.readline().strip()
 if not line:raise RuntimeError('stream worker exited unexpectedly')
 return line
worker=None
worker_hash=None
worker_log=None
worker_path=args.stream or args.hnsw
if worker_path:
 worker_hash=hashlib.sha256(worker_path.read_bytes()).hexdigest()
 worker_log=tempfile.TemporaryFile(mode='w+t')
 env={k:v for k,v in os.environ.items() if not k.startswith('HNSW_BATCH_')}
 command=[str(worker_path.resolve())]
 if args.hnsw:
  env.update(HNSW_BATCH_IOREPORT='1',HNSW_BATCH_FACTORIAL='1')
  command+=['8192','64','256','512','1','42','2']
 worker=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=worker_log,env=env,text=True)
observations=[]
try:
 ready=line_with_timeout(worker) if worker else None
 expected_ready='HNSW_READY,8192,64,256,512,42,B8W2,0.977734375' if args.hnsw else 'READY,268435456'
 if worker and ready!=expected_ready:raise RuntimeError('invalid worker ready/configuration/recall')
 phases=['idle_before','read','idle_after'] if worker else ['background']
 windows=[(phase,i) for phase in phases for i in range(3)]
 if args.paired_background:
  windows=[(phase,i) for i in range(3) for phase in (['background','read'] if (i+args.pair_first)%2==0 else ['read','background'])]
 for phase,i in windows:
  a=sample(sub,actual,None);t0=time.monotonic_ns()
  if not a:raise RuntimeError('sample unavailable')
  work=None
  if phase=='read':
   worker.stdin.write('RUN\n');worker.stdin.flush()
   line=line_with_timeout(worker)
   fields=line.split(',')
   if args.hnsw:
    if len(fields)!=4 or fields[0]!='HNSW_DONE':raise RuntimeError('invalid HNSW output')
    queries,results,elapsed_ns=map(int,fields[1:])
    if queries<=0 or queries%256 or results!=queries*10 or elapsed_ns<2000000000:raise RuntimeError('invalid HNSW work')
    work={'raw':line,'queries':queries,'results':results,'elapsed_ns':elapsed_ns}
   else:
    if len(fields)!=5 or fields[0]!='DONE':raise RuntimeError('invalid stream output')
    passes,logical_bytes,elapsed_ns,checksum=map(int,fields[1:])
    if passes<=0 or logical_bytes!=passes*268435456 or checksum!=passes*33554432 or elapsed_ns<500000000:
     raise RuntimeError('invalid stream work/checksum')
    work={'raw':line,'passes':passes,'logical_bytes':logical_bytes,'elapsed_ns':elapsed_ns,'checksum':checksum}
  else:time.sleep(2 if args.paired_background else .5)
  b=sample(sub,actual,None);t1=time.monotonic_ns()
  if not b:raise RuntimeError('sample unavailable')
  diff=delta(a,b,None)
  if not diff:raise RuntimeError('delta unavailable')
  before=read_channels(a);after=read_channels(b);change=read_channels(diff)
  for label in expected:
   if after[label]['bytes']-before[label]['bytes']!=change[label]['bytes']:
    raise RuntimeError('raw delta mismatch/reset/wrap')
  observations.append({'phase':phase,'ordinal':i,'elapsed_ns':t1-t0,'work':work,'before':before,'after':after,'delta':change})
  for x in [diff,a,b]:release(x)
finally:
 if worker:
  worker.stdin.close()
  try:worker.wait(timeout=5)
  except subprocess.TimeoutExpired:
   worker.kill();worker.wait()
  worker.stdout.close()
if worker and worker.returncode!=0:raise RuntimeError('stream worker failed')
if worker_path and hashlib.sha256(worker_path.read_bytes()).hexdigest()!=worker_hash:raise RuntimeError('worker binary changed')
worker_stderr=None
if worker_log:
 worker_log.seek(0);worker_stderr=worker_log.read();worker_log.close()
if args.hnsw and 'BATCH_VERIFIED,256,0.977734375' not in worker_stderr:raise RuntimeError('HNSW equivalence marker missing')
for x in [channels,actual,group,key]:release(x)
# Subscription lives until this short-lived probe exits; no undocumented release call.
args.output.write_text(json.dumps({'scope':'CPU-cluster system-wide observation; workload selected by --stream/--hnsw, not process-exclusive traffic; background activity uncontrolled', 'paired_background':args.paired_background, 'pair_first':args.pair_first, 'stream_binary_sha256':worker_hash if args.stream else None, 'hnsw_binary_sha256':worker_hash if args.hnsw else None, 'worker_ready':ready, 'worker_stderr':worker_stderr, 'stream_source_sha256':hashlib.sha256((Path(__file__).resolve().parents[1]/'benches/stream_memory.rs').read_bytes()).hexdigest() if args.stream else None, 'hnsw_source_sha256':hashlib.sha256((Path(__file__).resolve().parents[1]/'benches/batch_staging.rs').read_bytes()).hexdigest() if args.hnsw else None, 'system':platform.platform(), 'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'observations':observations},indent=2)+'\n')
print('Verified intervals and raw deltas:',len(observations),args.output)
