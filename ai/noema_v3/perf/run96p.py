#!/usr/bin/env python3
# Instrumented bounded-96MB harness: identical to run96.py EXCEPT stdin line 5
# (progress path) is a real file instead of "-", and a watcher thread timestamps
# every progress-stage transition. Progress writes are pure side-channel I/O
# (nv3_ut_write_progress), no numerics involved.
# Usage: python3 run96p.py <binary> <out_dir> [corpus]
import subprocess, time, os, resource, sys, hashlib, struct, threading

BIN = sys.argv[1]
OUT = sys.argv[2]
CORPUS = sys.argv[3] if len(sys.argv) > 3 else "/tmp/p96/corpus.tr.txt"
os.makedirs(OUT, exist_ok=True)
PROG = OUT + "/prog.bin"
if os.path.exists(PROG):
    os.remove(PROG)

stdin_lines = [CORPUS, "-", OUT + "/out.npg3", OUT + "/out.nv3g", PROG, OUT + "/soa"]

t0 = time.time()
stop = threading.Event()

def watch():
    last = None
    with open(OUT + "/phases.txt", "w") as f:
        f.write("t_rel stage total bytes_done\n")
        f.write("0.000 START 0 0\n")
        f.flush()
        while not stop.is_set():
            try:
                with open(PROG, "rb") as pf:
                    data = pf.read(24)
                if len(data) == 24:
                    cur, tot, bd = struct.unpack("<3q", data)
                    if cur != last:
                        last = cur
                        f.write("%.3f %d %d %d\n" % (time.time() - t0, cur, tot, bd))
                        f.flush()
            except (FileNotFoundError, OSError):
                pass
            time.sleep(0.2)

th = threading.Thread(target=watch, daemon=True)
th.start()

with open(OUT + "/stdout.txt", "wb") as fo, open(OUT + "/stderr.txt", "wb") as fe:
    p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=fo, stderr=fe,
                         cwd="/home/user/ziglir")
    p.communicate(input=("\n".join(stdin_lines) + "\n").encode())
wall = time.time() - t0
stop.set()
th.join(timeout=2)
peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0

with open(OUT + "/phases.txt", "a") as f:
    f.write("%.3f END 100 0\n" % wall)

soa_dir = OUT + "/soa"
n_shards = 0
if os.path.isdir(soa_dir):
    n_shards = len([d for d in os.listdir(soa_dir) if d.startswith("shard_")])

ckpt_sha = ""
if os.path.exists(OUT + "/out.npg3"):
    ckpt_sha = hashlib.sha256(open(OUT + "/out.npg3", "rb").read()).hexdigest()[:16]

kv = {}
with open(OUT + "/stdout.txt", errors="replace") as f:
    for line in f:
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

metrics = ["ok", "warm_start_ok", "deep_total_rows", "soa_shard_count", "deep_shards",
           "deep_bad_shards", "deep_bytes", "deep_budget", "deep_chunk_rows",
           "deep_optimizer_steps", "deep_slices", "deep_rows_untrained",
           "deep_bpb_first", "deep_bpb_last", "deep_bpb_merged",
           "deep_gnorm_sq_max", "deep_gnorm_max", "deep_deadline_stop",
           "deep_skipped_nonfinite_steps", "deep_clipped_steps", "soa_docs",
           "corpus_bytes", "ingest_loss", "anti_verbatim_audit_ok",
           "window_len", "window_steps", "window_bytes", "npg_steps"]
with open(OUT + "/VERIFY.txt", "w") as f:
    f.write("WALL_S=%.1f\nPEAK_RSS_MB=%.1f\nEXIT=%d\nSOA_SHARDS_ON_DISK=%d\nCKPT_SHA256_16=%s\n"
            % (wall, peak_mb, p.returncode, n_shards, ckpt_sha))
    for m in metrics:
        f.write("%s=%s\n" % (m, kv.get(m, "")))
print(open(OUT + "/VERIFY.txt").read())
print(open(OUT + "/phases.txt").read())
