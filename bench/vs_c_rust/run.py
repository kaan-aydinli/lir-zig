#!/usr/bin/env python3
"""Cross-language runner. Missing targets are reported as N/A; --strict makes them fatal."""
from __future__ import annotations
import argparse, math, os, pathlib, shutil, statistics, subprocess, sys, tempfile, time
HERE=pathlib.Path(__file__).resolve().parent; ROOT=HERE.parents[1]; CORPUS=HERE.parent/'rust_compare'
LIR=pathlib.Path(os.environ.get('LIR_BIN',ROOT/'zig-out/bin/lir'))
CAT={'01_matrix_mul':'fp_vector_matrix','02_nbody':'fp_vector_matrix','03_sieve':'scalar_control','04_mandelbrot':'fp_vector_matrix','05_collatz':'scalar_control','06_fib_mod':'scalar_control','07_prime_count':'scalar_control','08_bitmix':'scalar_control','09_tak':'calls_modules','10_isqrt':'scalar_control','11_kmeans':'fp_vector_matrix'}
ALL=['scalar_control','fp_vector_matrix','memory_bounds_struct','calls_modules','parallel','end_to_end']
def run(cmd,**kw): return subprocess.run(cmd,text=True,capture_output=True,**kw)
def main():
 p=argparse.ArgumentParser(); p.add_argument('--targets',default='auto',help='auto or comma-separated lir,c,rust'); p.add_argument('--cc',choices=['auto','clang','gcc'],default='auto'); p.add_argument('--warmup',type=int,default=2); p.add_argument('--rounds',type=int,default=9); p.add_argument('--only',choices=ALL); p.add_argument('--dump-asm',action='store_true'); p.add_argument('--strict',action='store_true'); p.add_argument('--perf',action='store_true'); a=p.parse_args()
 if a.rounds<1 or a.warmup<0:p.error('rounds >= 1 and warmup >= 0 required')
 requested=['lir','c','rust'] if a.targets=='auto' else [x.strip() for x in a.targets.split(',')]
 if any(x not in ('lir','c','rust') for x in requested):p.error('--targets must be auto or comma-separated lir,c,rust')
 cc=shutil.which('clang') if a.cc in ('auto','clang') else shutil.which('gcc')
 if a.cc=='gcc':cc=shutil.which('gcc')
 elif a.cc=='clang' and not cc: print('N/A C (missing: clang)',file=sys.stderr)
 elif a.cc=='auto' and not cc:cc=shutil.which('gcc')
 langs=[x for x in requested if x!='c']; avail={'lir':LIR.is_file(),'c':bool(cc),'rust':bool(shutil.which('rustc'))}
 missing={x:('LIR binary' if x=='lir' else 'clang/gcc' if x=='c' else 'rustc') for x in requested if not avail[x]}
 expected={k:v for k,v in (ln.split('\t',1) for ln in (CORPUS/'expected.txt').read_text().splitlines() if ln and not ln.startswith('#'))}
 asmroot=HERE/'asm'; asmroot.mkdir(exist_ok=True)
 print('category,benchmark,target,median_ms,p95_ms,stdev_ms,output,status')
 failures=0; source_gaps=False
 with tempfile.TemporaryDirectory(prefix='lir-vs-') as tmp:
  td=pathlib.Path(tmp)
  for name in sorted(CAT):
   cat=CAT[name]
   if a.only and a.only!=cat:continue
   sources={'lir':CORPUS/f'{name}.lir','c':CORPUS/'c'/f'{name}.c','rust':CORPUS/'rust'/f'{name}.rs'}; built={}; outputs={}
   for lang in requested:
    if not avail[lang] or not sources[lang].exists():continue
    exe=td/f'{name}-{lang}'; src=sources[lang]
    if lang=='lir':cmd=[str(LIR),'build',str(src),'-O2','--backend=native','-o',str(exe)]
    elif lang=='c':cmd=[cc,'-O3','-march=native','-flto','-fno-math-errno','-I',str(src.parent),str(src),'-o',str(exe)]
    else:cmd=['rustc','-C','opt-level=3','-C','target-cpu=native','-C','lto=fat','-C','codegen-units=1',str(src),'-o',str(exe)]
    b=run(cmd)
    if b.returncode: print(f'ERROR build {name}/{lang}: {b.stderr}',file=sys.stderr); failures+=1; continue
    q=run([str(exe)],timeout=900)
    if q.returncode:print(f'ERROR run {name}/{lang}: {q.stderr}',file=sys.stderr);failures+=1;continue
    output=q.stdout.strip(); want=expected.get(name+'.lir')
    if want is not None and output.splitlines()[0]!=want:print(f'ERROR output {name}/{lang}: {output!r} != {want!r}',file=sys.stderr);failures+=1;continue
    built[lang]=exe;outputs[lang]=output
    if a.dump_asm:
     dest=asmroot/f'{name}_{lang}.s'
     dis=shutil.which('objdump')
     if dis:
      ar=run([dis,'-d','-Mintel',str(exe)])
      if ar.returncode==0:dest.write_text(ar.stdout)
      else:print(f'objdump unavailable {name}/{lang}: {ar.stderr.strip()}',file=sys.stderr)
     else:print(f'objdump missing; assembly unavailable for {name}/{lang}',file=sys.stderr)
   if len(set(outputs.values()))>1:print(f'ERROR outputs differ for {name}: {outputs}',file=sys.stderr);failures+=1
   vals={k:[] for k in built}; order=list(built)
   for _ in range(a.warmup):
    for x in order:run([str(built[x])])
   for r in range(a.rounds):
    rotated=order[r%len(order):]+order[:r%len(order)] if order else []
    for x in rotated:
     cmd=[str(built[x])]
     if a.perf and shutil.which('perf'):cmd=['perf','stat','-e','cycles,instructions,branches,branch-misses,LLC-load-misses','--',*cmd]
     t=time.perf_counter_ns();z=run(cmd,timeout=900); vals[x].append((time.perf_counter_ns()-t)/1e6)
   for x in requested:
    if x not in vals:print(f'{cat},{name},{x},N/A,N/A,N/A,,N/A (missing: {missing.get(x,"source")})');continue
    v=vals[x]; print(f'{cat},{name},{x},{statistics.median(v):.4f},{sorted(v)[math.ceil(.95*len(v))-1]:.4f},{statistics.pstdev(v) if len(v)>1 else 0:.4f},{outputs[x]!r},PASS')
  represented=set(CAT.values())
  for gap in ALL:
   if a.only and gap!=a.only: continue
   if gap not in represented:
    source_gaps=True
    for x in requested:print(f'{gap},(no paired corpus),{x},N/A,N/A,N/A,,N/A (missing: equivalent checked-in benchmark sources)')
 if missing:print('Missing targets: '+', '.join(f'{k} ({v})' for k,v in missing.items()),file=sys.stderr)
 if a.strict and (missing or source_gaps):return 2
 return 1 if failures else 0
if __name__=='__main__':raise SystemExit(main())
