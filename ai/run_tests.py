#!/usr/bin/env python3
"""SEL test çalıştırıcısı — testler × backend'ler, paralel işçi havuzuyla.

Kullanım: python3 ai/run_tests.py
Çıkış kodu 0 ise hepsi geçti.

İşçiler: her (test, backend) çifti bağımsız bir iştir (derle + çalıştır +
beklenenle karşılaştır). Havuz varsayılan olarak min(2, cpu_count) işçiyi
paralel koşturur — ana makine 2 çekirdekli olduğu için 2 seçildi;
`LIR_TEST_JOBS=N` ile değiştirilebilir (N=1 eski sıralı davranıştır).
Çıkış transkripti DETERMİNİSTİKTİR: sonuçlar, işler hangi sırayla biterse
bitsin, keşif sırasına (dosya adı × backend) göre yazdırılır.

BELLEK KAPISI (zorunlu ders, Bölüm 14): 3,9 GB'lik bu ana makinede iki
belle-ağır iş eşzamanlı başlayınca MemAvailable ~28 MB'a düştü, swap olmadığı
için çekirdek thrash'e girdi ve basit `ps` bile dakikalarca yanıt vermedi.
Ölçülen kök neden: TEK bir `lir run` (noema testleri) zig derlemesinde ~1,8 GB
tepe RSS kullanıyor — başlatma anındaki eşik ne olursa olsun iki eşzamanlı
derleme bu host'u taşırıyor. Bu yüzden her iş, alt süreci başlatmadan önce
/proc/meminfo'dan MemAvailable okur ve LIR_TEST_MIN_MB (varsayılan 2560 MB —
tek işin 1,8 GB tepesi + taban yük için baş payı) altındaysa bekler; 300 s
sonra yine de dener (kilitlenme yerine yavaşlama). Kapı küçük işlerin
paralelliğini bozmaz (hafif derlemeler ~0,4 GB), ağır noema derlemelerini ise
etkili biçimde sıraya dizer — kazanç, hafif işlerin ve çalıştırma
fazlarının örtüşmesinden gelir. ≥8 GB'lik host'larda LIR_TEST_MIN_MB=1536
paralelliği yeniden açar.
"""
import glob
import os
import tempfile
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIR = os.path.join(ROOT, "zig-out", "bin", "lir")
TMPDIR = tempfile.mkdtemp(prefix="lirtest_")
# The framework is LIR-only: every test runs on the native backend, which
# compiles the IR straight to x86-64. The C and VM backends still exist in the
# compiler (they are part of the language, not of this framework), but the AI
# stack is not measured or accepted through them any more, so they are not part
# of the suite. `LIR_TEST_BACKENDS=native,c` restores the old sweep for a
# one-off check while porting something.
BACKENDS = [b.strip() for b in os.environ.get("LIR_TEST_BACKENDS", "native").split(",") if b.strip()]


def mem_available_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError):
        return None
    return None


def wait_for_memory():
    """Bellek kapısı: MemAvailable eşiğin altına düştüyse iş başlatmayı ertele."""
    try:
        min_mb = int(os.environ.get("LIR_TEST_MIN_MB", "2560"))
    except ValueError:
        min_mb = 2560
    deadline = time.time() + 300.0
    while time.time() < deadline:
        avail = mem_available_mb()
        if avail is None or avail >= min_mb:
            return
        time.sleep(0.5)


def job_count():
    raw = os.environ.get("LIR_TEST_JOBS", "")
    if raw.strip():
        try:
            n = int(raw)
            if n >= 1:
                return n
        except ValueError:
            pass
    # Varsayılan 1: ÖLÇÜLDÜ (Bölüm 14) — bu sandbox 3,9 GB RAM / 2 çekirdek ve
    # tek bir noema `lir run` derlemesi ~1,8 GB tepe RSS kullanıyor. jobs=2 iki
    # kez denendi, ikisinde de MemAvailable ~28-85 MB'a düştü ve swap'sız
    # çekirdek thrash'e girdi (basit komutlar dakikalarca yanıtsız). Ağır
    # derlemeler bu host'ta ÖRTÜŞEMEZ; bellek kapısı (2560 MB) yarışı büyük
    # ölçüde kapatır ama küçük işlerde kalıntı risk sürer. ≥8 GB host'larda
    # `LIR_TEST_JOBS=2` (gerekirse `LIR_TEST_MIN_MB=1536`) paralelliği açar.
    return 1


def collect_jobs(tests):
    """(name, test_path, expected, backend, opt, max_steps) iş listesi + ATLA satırları.

    Liste keşif sırasında kurulur; çalıştırma ve YAZDIRMA bu sırayı korur.
    """
    jobs = []
    skips = []
    for t in tests:
        name = os.path.basename(t)[:-4]
        exp_path = t[:-4] + ".expected"
        if not os.path.exists(exp_path):
            skips.append(name)
            continue
        with open(exp_path) as f:
            expected = [l for l in f.read().splitlines() if l.strip()]

        # AI yığını LIR-only: kaynak `.lir`, hedef native makine kodu. Bu
        # yüzden varsayılan tek backend `native` (BACKENDS). Test dosyasının
        # ilk satırındaki `// backends:` satırı artık yalnızca bu varsayılanı
        # daraltmak/başka bir kerelik genişletmek için duruyor; depodaki tüm
        # testler `// backends: native` diyor.
        backends = BACKENDS
        with open(t) as f:
            head = [f.readline() for _ in range(4)]
        if head[0].startswith("// backends:"):
            backends = [x.strip() for x in head[0].split(":", 1)[1].split(",")]

        # `// vars: key` — bu testin transkripti makineye bağlı değerler taşır
        # (süre, hız, bayt/saniye). O satırlar `ANAHTAR=` biçiminde olduğu için
        # `// vars:` listesindeki anahtarlarla eşleşen satırlar karşılaştırmadan
        # önce atılır; test yine de çalışır ve kalan satırların birebir aynı
        # olması gerekir. Ölçüm testleri böylece deterministik kalır: yapısal
        # satırlar sabit, ölçüm satırları raporlanır ama pinlenmez.
        vars_prefixes = []
        for line in head:
            if line.startswith("// vars:"):
                vars_prefixes = [x.strip() for x in line.split(":", 1)[1].split(",")]

        # `// opt: -O1` — varsayılan optimizasyon seviyesini değiştirir.
        # Bir fixture, seviye-bağımlı davranışı sınamak için belirli bir seviyeyi
        # açıkça sabitleyebilir; O2_SEGFAULT.md tarihsel bağlam sağlar.
        opt = "-O2"
        for line in head:
            if line.startswith("// opt:"):
                opt = line.split(":", 1)[1].strip()

        # `// max-steps: N` — VM backend'inin fail-closed adım bütçesini bu
        # test için açıkça yükseltir. Issue #4 VM'e varsayılan 1e9 adım bütçesi
        # getirdi (sonsuz döngüleri exit=124 ile durdurur). Bazı testler
        # (ör. 40_noema_decoder: ~25 MB ağırlık memset'i + çoklu train/generate)
        # meşru şekilde 1e9'dan fazla VM adımı gerektirir; native ve C aynı
        # kaynağı anında doğru çalıştırır. Bütçe test bazında, yine sonlu ve
        # açık olarak verilir — sessiz devre dışı bırakma yok, runaway döngüler
        # hâlâ bu sonlu sınırda yakalanır.
        max_steps = None
        for line in head:
            if line.startswith("// max-steps:"):
                max_steps = line.split(":", 1)[1].strip()

        for b in backends:
            jobs.append((name, t, expected, b, opt, max_steps, vars_prefixes))
    return jobs, skips


def run_job(job):
    """Tek (test, backend) işi: derle+çalıştır+beklenenle karşılaştır.

    Dönüş: (ok, lines) — lines, transkripte keşif sırasında yazdırılacak
    hazır satırlar (ok/FAIL + FAIL detayları). Yan durum yok: exe adı
    (name, backend) çiftine göre benzersiz, işçiler çakışmaz.
    """
    name, t, expected, b, opt, max_steps, vars_prefixes = job
    run_args = [LIR, "run", t, "--backend=" + b]
    if max_steps is not None and b == "vm":
        run_args += ["--max-steps=" + max_steps]
    if opt == "-O2":
        # Varsayılan yol: `run` alt komutu (backend seçilebilir).
        wait_for_memory()
        r = subprocess.run(run_args, capture_output=True, text=True)
    else:
        # Özel optimizasyon seviyesi: önce derle, sonra çalıştır.
        exe = os.path.join(TMPDIR, "lirtest_" + name + "_" + b)
        wait_for_memory()
        bc = subprocess.run([LIR, "build", t, opt, "-o", exe],
                            capture_output=True, text=True)
        if bc.returncode != 0:
            return False, [f"  FAIL {name:<16} {b} (derleme: -O opt)",
                           f"       {bc.stderr[:300]}"]
        r = subprocess.run([exe], capture_output=True, text=True)
    got = [l for l in r.stdout.splitlines() if l.strip()]
    if vars_prefixes:
        got = [l for l in got
               if not any(l.startswith(pfx) for pfx in vars_prefixes)]
    if got == expected:
        return True, [f"  ok   {name:<16} {b}"]
    lines = [f"  FAIL {name:<16} {b}",
             f"       beklenen: {expected}",
             f"       alinan  : {got}"]
    if r.stderr.strip():
        lines.append(f"       stderr: {r.stderr[:300]}")
    return False, lines


def main():
    if not os.path.exists(LIR):
        print(f"hata: {LIR} yok — once `zig build -Doptimize=ReleaseFast`")
        return 1
    tests = sorted(glob.glob(os.path.join(ROOT, "ai", "tests", "*.lir")))
    if not tests:
        print("hata: ai/tests/*.lir bulunamadi")
        return 1

    jobs, skips = collect_jobs(tests)
    n_workers = job_count()
    print(f"isler: {len(jobs)}  isci: {n_workers}")

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(run_job, jobs))

    passed = failed = 0
    for name in skips:
        print(f"  ATLA {name} (beklenen dosya yok)")
    for job, (ok, lines) in zip(jobs, results):
        b = job[3]
        if ok:
            passed += 1
        else:
            failed += 1
        for l in lines:
            print(l)
    print(f"\ngecen: {passed}  basarisiz: {failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
