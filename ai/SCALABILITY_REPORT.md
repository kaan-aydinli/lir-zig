# NOEMA v3 — Ingest Ölçeklenebilirlik Raporu (kapasite sınırını kaldırma)

**Tarih:** 2026-11-26 (Adım 1–3) · **2026-11-28 (Adım 4)** · **Branch:** `arena/ca2f152c-ziglir`
**Kapsam kararı (kullanıcı, 2026-11-26):** *ingest* (veri işleme) kapasitesini kaldır; model grafiği sabit kapasiteli kalır. Önce LIR dilini olgunlaştır, sonra LIR içinde çöz.
**Kapsam genişletmesi (kullanıcı, 2026-11-28):** *"kapasite sınırı olmasın … öğrenilen veri sınırı olmasın"* → model grafiğinin kendi sabit kapakları da kaldırıldı (Adım 4). Bölüm 4.2 buna göre yeniden yazıldı.
**Kural:** Tüm sayılar gerçek ölçümlerdir (`/proc VmHWM` peak RSS, gerçek eğitim/inference çalıştırmaları). Uydurma sonuç yok.

---

## 1. Sorun: capacity ceiling nerede idi

| Sınır | Eski değer | Etki |
|---|---|---|
| Corpus RAM'e tümü | **4 MiB cap** (`nv3_ut_read_file_cap`) | >4 MiB corpus **sessizce** ilk 4 MiB'e kırpılırdı (`ok=1`, hata yok) |
| Server upload cap | 64 MiB | 4–64 MiB yüklemeler **%75+ sessiz veri kaybı**na uğrardı |
| Derin shard okuma | `nv3_pread_slice` offset 0'dan atlar | **O(offset)** — 256 MB'dan 8 bayt = 63 ms |
| Pozisyonel I/O builtin | **yok** (`@lseek/@pread/@mmap` tanımsız) | thread-safe rastgele erişim imkânsız |

**Ölçülen kanıt (16 MB corpus):** eski trainer `soa_docs=5584` (kırpylmış), %75 veri kaybı, `ok=1`.

Adım 1–3 SoA **veri deposu** yolunu düzeltti, ama grafiğin kendisi hâlâ dört sabit
sayıyla ne kadar verinin *öğrenilebileceğine* karar veriyordu ve bunların üçü
sessizce başarısız oluyordu:

| Sınır (grafik ingester'ı) | Eski değer | Etki |
|---|---|---|
| `NV3_SYN_MAX_ATOMS` | **24576** | Sözlük dolunca `intern_atom` -1 döner, tokenizer'ın `if wid >= 0`'ı kelimeyi **sayaçsız, hatasız** atar |
| `NV3_SYN_MAX_ARENA` | **393216 (384 KiB)** | Aynı sessiz yol — kelime baytları sığmaz, kelime kaybolur |
| `NV3_SYN_MAX_TOKS` | **131072** | Doc döngüsünün **kendi koşulu** ingest'i durdurur |
| `NV3_SYN_MAX_TOPICS` | **1024** | `n_docs < MAX_TOPICS` doc'ları **kaydetmeyi** durdurur |
| Loader tavanları | `na <= 24576`, `alen <= 2 MiB` | Meşru büyük bir grafiği **diskten reddeder** |
| Trainer örnek cap'i | `read_file_cap(in_txt, 4194304)` | Model grafiği corpus'un yalnız ilk **4 MiB**'inden öğrenirdi |

**Ölçülen kanıt (aynı 12000 doc / 3.416.876 B corpus):** eski grafik
`atoms=10256 arena=152812 topics=1024` → corpus'un **%8,5**'i öğreniliyor, `ok=1`.

---

## 2. Yapılanlar (3 atomik adım, PoC-first)

### Adım 1 — Dil olgunluğu: `@pread` / `@pwrite` / `@lseek` (commit `6c045f8`)
O(1), stateless, **thread-safe** pozisyonel I/O. 4 backend'de implement (native x86-64 SYS_pread64=17/pwrite64=18/lseek=8; VM `File.pread/pwrite/seek*`; C POSIX `pread/pwrite/lseek`; wasm32-wasi `-ENOSYS`, mevcut `@open/@read` ile tutarlı). `call_read`'in fail-closed negatif-count trap (ud2) + ptr/len bounds kontrolü birebir korundu.

**PoC ölçümü (256 MB dosya, offset 256 MB'dan 8 bayt okuma):**

| yol | süre |
|---|---|
| eski skip-read (`nv3_pread_slice`) | **63.245.101 ns (63 ms)** — O(offset) |
| yeni `@pread` (native) | **1.484 ns** — O(1) |
| **kazanç** | **~42.000×** |

`@pread` stateless doğrulandı: çağrı sonrası dosya offset'i değişmedi (`pos_after_pread=268435456`) → paralel shard worker'ları paylaşılan offset'te yarışmaz.

### Adım 2 — Sınırlı-bellekli streaming multi-shard ingest (commit `35385ee`)
`nv3_stream_pack_shards(in_path, out_root, chunk_bytes, prov, ...)`: corpus'u **sabit boyutlu pencere**den akıtır (O(chunk) bellek, corpus boyutundan **bağımsız**), her `<veriayrimi>` doc'unu mevcut `nv3_soa_pack_veriayrimi` ile `out_root/shard_N`'e paketler. Chunk reads `@pread` ile.

**Sınır güvenliği (sessiz kırpma/fallback yok):**
- Chunk sınırını aşan doc → sonraki pencereye **taşınır** (bölünmez/kaybolmaz).
- Work buffer'dan büyük tek doc → **fail-closed** `NV3_STREAM_ERR_DOC_TOO_LARGE`.
- Read/short-read/pack hatası → negatif error code; kısmi ingest asla success sayılmaz.

**Ölçülen bellek (native, `/proc VmHWM` peak RSS):**

| corpus | chunk | shard | docs | peak RSS |
|---|---|---|---|---|
| 16 MB | 256 KiB | 65 | 22.351 | **21,8 MB** |
| 32 MB | 256 KiB | 129 | 44.669 | **21,8 MB** ← corpus 2×, RSS aynı |
| 32 MB | 4 MiB | 9 | 44.669 | 123,0 MB ← chunk 16×, RSS ~5,6× |

→ **Bellek `chunk_bytes` ile ölçeklenir, corpus boyutuyla DEĞİL.** Tüm doc'lar korundu.

### Adım 3 — Streaming'i üretim trainer'ına bağla (commit `0eda3f1`)
Upload trainer artık SoA shard'ını RAM'deki örnekten paketlemek yerine **tüm corpus'u** `NV3_UT_STREAM_CHUNK=1 MiB` pencereyle `out_soa/shard_N`'e akıtıyor; shard başına `manifest_guard`-uyumlu `shard_meta.json` yazıyor. Başarısız/kısmi ingest **fail-closed** (`error=soa_stream_ingest_failed`).

**16 MB corpus, eski vs yeni:**

| | soa_docs | shard | veri kaybı |
|---|---|---|---|
| eski (4 MiB cap) | 5.584 | tek | **%75 sessiz** |
| yeni (streaming) | **22.351** | 17 | **yok** |

**Tam trainer, 12 MB kaliteli corpus** (12.800 topic, 64.067 cümle, %100 benzersiz):
```
ok=1 topics=1024 atoms=1133 bigrams=4613 trigrams=10545
forbidden_4grams=17806 forbidden_sentences=5141 npg_steps=16
anti_verbatim_audit_ok=1 soa_docs=12800   (12 shard)
trainer peak RSS = 35,9 MB   wall = 16,2 s
```
Inference (aynı checkpoint, gerçek üretim):
- *Karadeniz…yağış rejimi* → 280 B: *"Kıyı ile dağ arasındaki uyum. Böylece Karadeniz yayla ekosistemlerinde erozyon kontrolü öne; yağış rejimi ve toprak geçirgenliği birlikte değerlendirilerek…"*
- *Yenilenebilir enerji…frekans* → 250 B: *"Enerji depolama tesislerinde en az ilkesi öne; … frekans kararlılığı için … kesinti süreleri kısalır."*
- *Seramik…sır kalitesi* → 247 B: *"Sır kimyası çalışmalarında … uzun vadeli bakım kalitesi ölçülebilir biçimde. Uygulamada seramik atölyelerinde sır kimyası."*

Hepsi `output_mode=noema_v3_weight_generation`, `anti_verbatim_verified=1`, `max_corpus_ngram_run=4`.

---

### Adım 4 — Grafik ingester'ı kapasitesi dinamik (2026-11-28)

**Faz A — sabit kapaklar yerine büyüyebilen yapılar.** Dört `NV3_SYN_MAX_*` →
beş `NV3_SYN_INIT_*` **başlangıç** boyutu + 2× büyüme: atom tabloları, arena,
intern hash tablosu, token akışı, doc indeksi. `@realloc` dilde yok, bu yüzden
her büyüme malloc-kopyala-free ve **önce tüm yeni tahsisler yapılıyor** (kısmi
büyüme durumunda eski yapı bozulmadan fail-closed dönüş). Gerçek tahsis hatası
hâlâ sessiz değil: `ING_OOM_*` bayrağı + sayılan kayıp (`gh[26]` bayraklar,
`gh[27]` kayıplar). Telemetri artık yalan söylemiyor: ilk tahsis büyüme olarak
sayılmıyor (küçük corpus `ingest_flags=0`).

Güvenlik kanıtı: başlangıç tahsisleri eski sabitlere **eşit**, yani önceden sığan
bir corpus hiçbir büyüme yolu almaz, probe sırası değişmez, atom id kaymaz.
Ölçüldü — 40-doc corpus'ta yama öncesi/sonrası kod **stdout `diff` boş**, `.nv3g`
**`cmp` eşit**, md5 `194d00fdcf8aab180674408f860a851b` her ikisinde.

**Faz B — 20-bit paketleme tavanı.** Bigram/trigram kenarları `(src << 20) | dst`
anahtarıyla sayılıyordu → atom 1048576'da `dst` bitleri `src`'ye taşar ve grafik
**hata vermeden yanlış kenar listesi** üretirdi. Sözlüğü sınırsız yapmak bu tavanı
da kaldırmayı zorunlu kıldı: shift artık **31** (id ≤ 2^31, anahtar pozitif kalır,
imzalı sort hâlâ `(src,dst)` sıralar). Trigram anahtarı **diske yazıldığı için**
shift formatın parçası: `gh[28]`'de taşınır, yeni graflar **sürüm 2** kaydedilir,
**sürüm 1 dosyaları yüklenir ve yazıldıkları shift ile aranır**
(`noema_v3_synth.lir` trigram araması `let ish = gh[28]`). Yanlış shift "daha az
bulmak" değil "hiç bulmamak" demek. Loader'ın iki sabitinin yerine tavanı olmayan
daha güçlü kontrol: her atom arena'da en az 1 bayt kaplar → `na <= alen`, ve
`@lseek(fd,0,SEEK_END)` ile okunan gerçek dosya boyutu istenen arena + 6 atom
tablosu + CSR başlığını içermeli (bozuk bir header en fazla kendi dosyasının ~2
katını isteyebilir).

**Faz C — trainer corpus'un tamamını okur.** `nv3_ut_read_file_cap(path, cap)`
büyük bir dosyanın ilk `cap` baytını döndürür ve "corpus 4 MiB" ile "corpus 16 MiB
ve dörtte üçünü kaybettin" arasında **ayırt edilemez** bir sonuç verir. Yeni
`nv3_ut_read_file_whole` boyutu dosyanın kendisinden alır (`@lseek`), tam o boyutta
buffer açar ve kısa okuma **hatadır**. Bellek yetmezse `error=failed_to_read_input_txt`
ile fail-closed; kısmi corpus'la eğitim yok. Zarfa üç alan eklendi:
`corpus_bytes=`, `ingest_flags=`, `ingest_loss=`.

**Ölçülen sonuçlar (gerçek çalıştırmalar):**

| Corpus | Eski | Yeni |
|---|---|---|
| 12000 doc / 3,42 MB (grafik) | `atoms=10256 arena=152812 topics=1024` | `atoms=120016 arena=1928972 topics=12000` · `ingest_flags=31` · `ingest_loss=0` |
| 28000 doc / 6,04 MB (trainer, E2E) | `topics=19564 atoms=156636` (4 MiB ön ek) | `topics=28006 atoms=224171` · `ok=1` · `anti_verbatim_audit_ok=1` · exit=0 |
| 40 doc (sığan corpus) | md5 `194d00fd…` | **bayt-özdeş**, `ingest_flags=0` |

`topics=28006` eski 1024 kapağının **27 katı**, `atoms=224171` eski 24576'nın
**9,1 katı** — ve trainer'ın `.npg3`/`.nv3g` çıktısı hâlâ üretim denetimini
(`phase10_prod_audit.py` bölüm 1–6) geçiyor.

**Kalıcı test:** `ai/tests/noema_v3_15_dynamic_ingest_capacity.lir` (native + c)
6 kontrol pinliyor: sığan corpus hiçbir şey büyütmez · dört kapak da aşılır ·
token akışı büyür · hiçbir şey düşmez (`flags=31`, `loss=0`) · v1 üretim
checkpoint'i hâlâ yüklenir ve kendi shift'i (20) ile gelir · v2 roundtrip tüm
sayıları ve shift'i korur.

**VM backend bilinçli olarak hariç.** VM heap'i 1 GiB'lik sanal adres penceresi
(`HEAP_BASE 0x4000_0000` … `ARRAY_TAG 0x8000_0000`) ve `@free` bu pencereyi
**geri almıyor**; `next_heap_addr` yalnız ileri gidiyor. Ölçüldü: 1500 doc VM'de
çalışıyor, 2000 doc `error.OutOfMemory` ile ölüyor — kelime başına geçici
buffer'lar pencereyi tüketiyor. Eski ingester 2000 doc'ta VM'de *çalışıyordu*,
çünkü 1024'ten sonrasını sessizce atıyordu. Yani bu bir ingester özelliği değil,
VM allocator özelliği: pencereyi genişletmek `ARRAY_TAG/MAP_TAG/CHAN_TAG`'i
taşımak + serbest aralıkları yeniden kullanmak demek (aşağıda, bölüm 4.6).

---

## 3. Regresyon durumu

| Suite | sonuç |
|---|---|
| `ai/run_tests.py` | **220/0** (yeni `noema_v3_14_stream_ingest` ×3 backend dahil) |
| `tests/backend_test.py` | **8/8 OK** (yeni `test_positional_io_pread_pwrite_lseek` ×3 backend ×3 seviye) |
| `zig build test` | **exit 0** |
| `phase10_prod_audit.py` | **[1]–[7] OK** (özellikle [5] upload training: exit=0, checkpoint'ler, non-verbatim chat) |

> phase10'un son canlı-HTTP adımında `401 Unauthorized` görülüyor — bu Issue #4'ün auth kapısının audit'in credential'sız isteğini reddetmesi; ingest/trainer ile **ilgisiz**, önceden var olan durum.

---

## 4. Dürüst fizik: "petabayt" için kalan nedir

Bu çalışma **ingest capacity ceiling'i kaldırdı** ve **sınırlı bellekli streaming + multi-shard** mimarisini kurdu. Gerçek PB için dürüst durum:

1. **✅ İşleme/ingest artık sınırsız (disk-bound):** corpus boyutundan bağımsız O(chunk) bellek ile herhangi büyüklükte veri akıtılıp shard'lanabilir. 32 MB'ta kanıtlandı; mimari (N shard, sabit bellek) PB'a uzanır.

2. **✅ Model grafiği kapasitesi de kaldırıldı (Adım 4, 2026-11-28).** Dört `NV3_SYN_MAX_*` sabiti yok; atom/arena/hash/token/doc yapıları büyüyor, loader tavanları dosya-boyutu çapraz kontrolüyle değişti, 20-bit paketleme tavanı shift 31 + sürüm 2 ile kaldırıldı, trainer corpus'un tamamını okuyor. **Kalan sınır bellek:** grafik metni + sözlüğü + kenar listelerini RAM'de tutar (ölçülen: 6 MB corpus → 224171 atom, ~10 MB graf), yani corpus boyutuyla ~lineer RAM. PB veri için disk-resident grafik (shard'lı sözlük, `@pread` ile sayfa sayfa arama) gerekir — mimari buna uygun ama **yapılmadı**, bu yüzden "PB grafiği" iddiası yok.

3. **⚠️ Disk genişlemesi:** SoA shard formatı girdi başına ~6,1 bayt yazar (stream 1 + prov 1 + reset 1/8 + weight f32 4 + docs.idx). 1 PB corpus → **~6,1 PB shard depolama**. Bu formatın kendisinden gelir; sıkıştırma/sparse-prov gelecekte azaltabilir.

4. **⚠️ Yatay dağıtım:** Tek makine PB'ı diskte tutabilir ama **tek sandbox fiziksel olarak PB demonstrate edemez**. Multi-shard formatı + thread-safe `@pread` paralel/dağıtık ingest'i **mümkün kılar** (her worker kendi offset aralığını `@pread` edip kendi shard'ını paketler); mevcut streaming sıralıdır, paralel worker fan-out bir sonraki optimizasyondur.

5. **⚠️ VM heap penceresi (1 GiB, geri alınmaz):** `--backend=vm` kendi tavanını koruyor: `allocHeap` her tahsise yeni bir sanal adres verir ve `@free` `next_heap_addr`'ı geri almaz, bu yüzden kümülatif tahsis (canlı küme değil) 1 GiB'ı geçemez. Büyük corpus'lar native/c'de çalışır. Çözüm: serbest aralıkları yeniden kullanan bir serbest liste ya da tag'leri (`ARRAY_TAG/MAP_TAG/CHAN_TAG/MUTEX_TAG/FN_TAG`) yukarı taşıyıp pencereyi genişletmek.

6. **⚠️ Manifest digest yolu hâlâ 32 MiB'lik tek sabit taşıyor.** `@sha256` tek-atış olduğundan `shard_meta.json` bir dosyanın özetini çıkarmak için dosyanın tamamını **tek bitişik buffer**'da istiyor. Corpus artık kapaksız olduğu için `weight.bin` (= 4 × stream) 32 MiB'ı aşabilir; bu durumda giriş **sessizce yanlış yayınlanmaz** — `shard_meta_omitted=` basılır ve giriş atlanır (fail-closed, gürültülü). Cap'i yükseltmek çözüm değil: sayıyı taşır ve ~4× corpus dosyayı RAM'e alarak peak belleği `main_buf`'ın çok üstüne çıkarır. Gerçek çözüm **streaming digest** (init/update/final) = artımlı bir `@sha256` builtin'i. Bu turun kapsamı dışında bırakıldı; bilinen tek kalan keyfi sabit budur.

7. **⚠️ Model derinliği hâlâ sabit (kısmi ilerleme + native codegen blocker'ı):** `NV3_NUM_SLICES=30` dilimi tek tek sayılıyor; genişlik (`d_model/d_k/d_h`) kapaksız ve ölçüldü — `d_model:2048` için 80.777.484 parametre / **2465,5 MiB** peak RSS (32 B/param = params+grads+Adam m+v, f64). Tavan makine RAM'i.

   **Yapılan (Phase A, commit'li):** `n_levels` alanı üç config struct'ına (`Nv3EkHnbConfig`, `Nv3TrainerCfg`, `Nv3EkHnbTrainer`) eklendi, 47 construction site'ı güncellendi (`NV3_DEFAULT_N_LEVELS=3`), ve `nv3_ek_hnb_create`'e **fail-closed guard** kondu (`n_levels < 1` veya `!= 3` → `panic`). Guard sayesinde derinlik uyumsuzluğu sessizce yanlış model üretmek yerine gürültülüyle reddediliyor. arch_hash bilinçli olarak değişmedi (kilitli `noema_v3_locked.npg3` checkpoint'i hash ile doğrulanıyor; derinlik güvenliği şu an guard + `total_params` çapraz kontrolüyle sağlanıyor). Mevcut 228 test + native/vm/c byte-özdeş korunuyor.

   **Blocker (Phases B/C ertelendi):** Dilim döngüsünü veri-güdümlü yapmak (seviye sayısı `n`, dilim düzeni `18+4n`, router `5n-3` skaler) için generic create/forward/backward loop'ları gerekiyor. Create() düzeni **bitişik stride-1 indeks** ile native-güvenli hale getirilebildi (doğrulandı: `offs[]` native/vm/c bit-exact). **Ancak forward/backward seviye döngüleri native backend'de SESSİZ miscompile'a düşüyor.** Kök neden bir **register-allocation bug'ı** (bkz. `ai/noema_v3/native_addr_miscompile_repro.lir`):

   - Dizi indeksi `CONST + NON_POW2_SCALE * loop_var` biçiminde olduğunda (ör. `offs[5 + 3*k]`), native -O1/-O2 çarpım terimini **sıfır olarak materialize ediyor** — her iterasyon aynı slota yazıyor/okuyor, trap yok, tanı yok (sessiz yanlış sonuç). -O0 ve vm/c doğru.
   - ASM kanıtı: `v11 = mul v57, v9` (3k) bir scratch'e (rax) hesaplanıp **ölü** kalıyor; her iki consumer (adres `add v11, v8` ve bounds-check `add v11, v56`) v11'i `xor %r9d,%r9d` ile **sabit 0** okuyor. Regalloc çarpımın dest register'ını consumer'ların okuduğu register'a bağlayamıyor; `v57` loop-carried (preheader'da `const 0`, back-edge'de `copy`).
   - Power-of-2 scale'ler (1,2,4,8) ve const-displacement'sız `scale*loop_var` etkilenmiyor; yalnız `const + non_pow2*loop_var` (ve ilgili çok-kullanıcılı loop register basıncı) miscompile oluyor.

   Forward seviye döngüsü ~13 loop-carried indeks/offset değişkeni taşıdığı için additive-induction workaround'u (create()'te çalıştı) forward'da yeterli olmadı (native'de `patch_folds`/`event_folds`/loss sapması).

   **İkinci workaround denemesi (2026-11-26, `@ptr_add` + taze-hesaplama) da yetersiz kaldı — belirleyici Heisenbug kanıtı:** Forward, loop-carried indeks/offset state'i sıfıra indirilip (yalnız `j` + 3 fold accumulator) tüm depth-derived offset'ler her iterasyonda `j`'den **taze skaler** hesaplanıp (`j*t_len*8`, `5+3*j`, `2*n+3*(j-1)`) `@ptr_add` + sabit-indeks ile tüketilecek şekilde yeniden yazıldı. Sonuç: VM bit-exact (referans `loss15=24597195158971296`), **native hâlâ diverge** (`loss15=24576041489276124`, ~%0.02; `patch`/`event`/`surp`/`hier` doğru ama `fuse`/loss/grad sapıyor). Ardından forward'a **geçici debug print'leri** (r_j/s_seq/fuse checksum'ları, aynı `@ptr_add(r_seq, j*t_len*d*8)` pattern'iyle okur) eklendiğinde **native loss bit-exact VM'e döndü** (`24597195158971296`) ve tüm ara checksum'lar (s_sum=-1031763, r0_sum=525415, r1=827150, r2=-4340, fuse=-229440) VM ile eşleşti. Print'ler kaldırılınca divergence geri geliyor. Bu bir **register-allocation Heisenbug'ı**: eklenen print'lerin değiştirdiği register baskısı/spacing, codegen'in `@ptr_add(r_seq, jj*t_len*d*8)` (non-pow2 çarpan `t_len*d=24`, loop-var `jj`) adres hesaplamasını doğru register'a bağlamasını tesadüfen sağlıyor. Debug print'leri production'da bırakılamaz (stdout'u değiştirir + maliyet).

   **Sonuç: hiçbir LIR-düzeyi workaround (direkt-indeks kaçınma, additive-induction, taze-hesaplama `@ptr_add`) gerçek forward fonksiyonunda native-regalloc bug'ını güvenilir şekilde önlemiyor.** Minimal repro'lar (`l1.lir`, `rsread.lir`, `s2.lir`) geçse de, gerçek forward'ın register baskısı altında bug geri geliyor. Kullanıcı kararıyla (2026-11-26) **kök neden `kor/native.zig` register allocator'da düzeltildi.**

   **🟢 KÖK NEDEN BULUNDU VE DÜZELTİLDİ (2026-11-26, `kor/native.zig`):** Bug sanıldığı gibi genel "loop-carried çarpım adres bağlama" değil, **`mul(3,5,9) + add imm → lea` füzyonunun planlama ve emission aşamaları arasındaki tutarsızlık**tı:
   - **Planlama** (`allocRegsForFn`, canlı-aralık taraması): bir `mul` (sabit 3/5/9) hemen bir `add` (sabit) tarafından izlendiğinde, multiply'ın canlı-aralığını bastırmak için `vreg_fused_skip[mul.dest] = true` işaretliyordu — ama **yalnız `def_cnt[mul.dest] == 1`'i kontrol ediyordu, multiply'ın BAŞKA okuyucusu var mı diye bakmıyordu.**
   - **Emission** (`compileIRInst`, füzyon bölgesi): lea füzyonunu yalnız multiply'ın **son kullanımı** bu add ise (`next.dest == mul.dest` veya `vreg_last_use[mul.dest] == cur_pos + 1`) ateşliyordu.
   - Repro'da `v11 = mul v57, v5` (=3k) **iki** kez okunuyor: `v12 = add v11, v8` (adres) **ve** `v18 = add v11, v56` (overflow/bounds guard). Planlama v11'i `fused_skip` işaretledi (def_cnt==1) → **v11 canlı-aralık/register alamadı**. Emission guard'ı ise v18 yüzünden (`last_use == cur_pos+3 ≠ cur_pos+1`) füzyonu **reddetti** → ayrı `mul`+`add` emit edildi, ama v11'in home register'ı yoktu. ASM kanıtı: `mov rax,r8; lea rax,[rax+rax*2]` (3k scratch rax'te, **ölü**) ardından `xor r9d,r9d; add r9,0x5` (v12 = 0+5, 3k **kayıp**) → her iterasyon `offs[5]`'e yazıyor (`o5=3 o8=0 o11=0`). Sessiz miscompile, trap/tanı yok.
   - **Fix:** planlama `fused_skip` koşulu, füzyonun **gerçekte emit edileceği** duruma birebir indirgendi — `mul_fuse_use_cnt[mul.dest] == 1` (tek okuyucu = izleyen add) eklendi (`countVregUses` ile fonksiyon başına bir kez sayılır). Tek kullanım olduğunda `vreg_last_use[mul.dest]` add'in pozisyonudur (`cur_pos+1`), emission füzyonu ateşler, bastırma sound olur; birden fazla kullanım olduğunda (repro'daki bounds guard) bastırma **yapılmaz**, multiply normal register alır, ayrı mul+add doğru emit edilir.
   - **Doğrulama (tümü gerçek koşu):** minimal repro artık `o5=1 o8=2 o11=3` (native -O0/-O1/-O2 + vm + c, hepsi); generic forward+backward **native -O2'de VM ile bit-exact** (`loss15=24597195158971296`, `bpb15=8449107494196644`, `surp15`, `patch=6`, `event=6`, `gradsum9=-4279413624` — Heisenbug kayboldu); test04 native `ek_hnb_full_grad_fd=1` (önceden 0 idi); `zig build test` exit 0 (compiler birim testleri geçti); **`run_tests.py` 228 geçti / 0 başarısız** (üç backend native/vm/c, noema_v3_01–15 + 61–65 dahil). Regalloc fix'i hiçbir回归 yapmadı.
   - Bu fix genel bir compiler doğruluk düzeltmesidir: `const + non_pow2(3/5/9)*loop_var` adresli **her** dizi erişimini (yalnız noema_v3 derinlik döngülerini değil) native -O1/-O2'de etkileyen sessiz miscompile'ı kaldırır. `ai/noema_v3/native_addr_miscompile_repro.lir` artık üç backend'de de doğru geçen bir **regresyon bekçisi** olarak tutuluyor.

8. **⚠️ Geçici pack belleği:** `nv3_soa_pack_veriayrimi` doc başına ~24×/byte geçici in-RAM genişleme yapar (prov/reset/weight i64/f64), chunk ile sınırlı. Küçük chunk belleği düşük tutar; disk formatlarını doğrudan kaynak baytlardan yazmak bu geçici maliyeti kaldırır (gelecek optimizasyon).

---

## 5. Değiştirilen dosyalar

| Dosya | Değişiklik |
|---|---|
| `src/bootstrap/kor/ir.zig` | `call_pread/call_pwrite/call_lseek` IROp + hasSideEffects |
| `src/bootstrap/ir_gen.zig` | `@pread/@pwrite/@lseek` isim→op eşleme |
| `src/bootstrap/kor/native.zig` | native x86-64 syscall emisyonu (ptr/len trap korumalı) |
| `src/bootstrap/kor/vm.zig` | VM `File.pread/pwrite/seek*` fail-closed |
| `src/bootstrap/kor/bridge.zig` | C POSIX `pread/pwrite/lseek` (+ Win `_lseeki64`) |
| `src/bootstrap/wasm_backend.zig` | wasm `-ENOSYS` (tutarlı) |
| `src/bootstrap/sema.zig` | arity tablosu (4/4/3) |
| `src/bootstrap/langref.zig` | builtin dokümantasyonu |
| `tests/backend_test.py` | `test_positional_io_pread_pwrite_lseek` |
| `ai/src/noema_v3/noema_v3_stream_ingest.lir` | **yeni**: streaming multi-shard ingest + `nv3_stream_shard_num_docs` |
| `ai/tests/noema_v3_14_stream_ingest.lir`(+`.expected`) | **yeni**: streaming regresyon testi |
| `ai/noema_v3_upload_trainer.lir` | SoA yolu streaming'e çevrildi (4 MiB cap kaldırıldı); **Adım 4:** `nv3_ut_read_file_whole` (kırpma yok, kısa okuma = hata), zarfta `corpus_bytes/ingest_flags/ingest_loss` |
| `ai/src/noema_v3/noema_v3_nv3g.lir` | **Adım 4:** `NV3_SYN_INIT_*` + 2× büyüme (`atoms/arena/ht/toks/docs_grow`, `atom_ensure`, `ht_find`, `ingest_free`, `scan_docs`, `tokenize_all`), `gh` 30 slot (`[26]` flags, `[27]` kayıp, `[28]` shift), checkpoint sürüm 2, `@lseek` boyut doğrulamalı loader, shift 31 |
| `ai/src/noema_v3/noema_v3_synth.lir` | **Adım 4:** trigram araması shift'i `gh[28]`'den okur |
| `ai/tests/noema_v3_15_dynamic_ingest_capacity.lir`(+`.expected`) | **yeni (Adım 4):** dinamik kapasite + v1/v2 format regresyonu (native, c) |

---

## 6. 600 MB pretraining koşusu ve sınır/kırpma denetimi

**Soru (kullanıcı):** *600 MB pretraining veri seti ile eğitim yap; sonrasında eğitimde bir
sınır/kırpma var mı kontrol et.* Aşağıdaki her sayı bu host'ta gerçekten koşuldu
(Intel Xeon @ 2.60 GHz, Ice Lake-SP, 2 core, **3939 MB RAM, swap 0**, 21 GB disk).

### 6.1 Veri: 600 MB corpus nasıl üretildi (dürüst tanım)

Bu ortamda gerçek web ölçekli Türkçe veriye ulaşım yok (dış erişim: github.com,
codeload.github.com, api.github.com, registry.npmjs.org, pypi.org,
files.pythonhosted.org). Repodaki en büyük corpus 582 KB, trainer'ın locked
corpus'u **646 bayt / 6 doc**.

`ai/noema_v3/build_pretrain_corpus_at_scale.py` (yeni) repodaki **her Türkçe
cümleyi** toplar (prose corpuslar + corpus üreticilerin topic tabloları + tüm
markdown + LIR kaynaklarındaki Türkçe yorum/string), tekilleştirir ve
`<veriayrimi>` ayraçlı doc'lar hâlinde hedef boyuta kadar deterministik olarak
yazar:

| özellik | değer |
|---|---|
| havuz | **1989 benzersiz cümle, 177.488 B** (kaynak: 3 prose, 20 markdown, 40 lir) |
| hedef | 600.000.000 B |
| üretilen | **600.000.454 B, 1.015.129 doc**, tekrar eden doc **0**, 10,5 s |
| sha256 (ilk 16) | `b6546cd376993c0c` |
| tekrar oranı | havuzun **3381 katı** |

Yani çıktı **doc düzeyinde benzersiz, cümle düzeyinde tamamen tekrarlı**: her
cümle insan yazımı gerçek Türkçe, her doc taze bir kombinasyon. Bu ayrım
sonuçları okurken önemli — atom/n-gram istatistikleri **havuzla** sınırlı kalır
(`atoms=7318` her ölçekte aynı), ingest/streaming/shard/bellek davranışı ise
**bayt miktarıyla** ölçeklenir; 600 MB'lık bu corpus ikincisini ölçmek içindir.

`--parts N` seçeneği aynı deterministik akışı **doc sınırında** N dosyaya böler.
Bölme sonradan değil üretimde yapılır, çünkü 600 MB'ı bellekte yeniden bölmek bu
host'ta kendisi OOM-kill ile sonuçlanıyor (ölçüldü: naive `read_text().split()`
öldürüldü).

**Kendine-referans uyarısı ve sabitlenmiş havuz.** Üretici repoyu taradığı için
havuz repo durumuna bağlıdır: bu 600 MB koşusu **1989 cümle / 177.488 B** havuzla
üretilmişti; koşunun kendi rapor ve harness dosyaları (bu bölüm, `soa_deep_step.lir`
yorumları) repoya eklenince havuz **2034 cümle / 180.369 B**'ye çıktı. Yani
`b6546cd376993c0c` sha256'lı corpus yalnızca o repo durumunda tekrar
üretilebilir. Tekrar üretilebilirlik için havuz sabitlendi:
`ai/noema_v3/pretrain_pool_snapshot.txt` (2034 cümle) ve `--pool-file` seçeneği —
snapshot ile iki koşu bayt-bayt aynı çıktı (2 MB probu, sha256
`4bfe57f605ba5695`, `cmp` eşit). Ölçülen ölçek/sınır sonuçları 45 cümlelik havuz
farkından etkilenmez: doc başına ~591 B, doc sayısı 1.015.129, hedef bayt ve
bellek/süre davranışı aynı kalır. Script artık `--pool-file` verilmediğinde bu
bağımlılığı stderr'da uyarı olarak basıyor.

### 6.2 Tek koşu: 600 MB OOM-kill ile ölüyor (fail-closed değil)

```
/tmp/vw/upload_trainer  <  600.000.454 B corpus
→ exit=-9 (SIGKILL, OOM-killer)  wall=84.1 s  peak VmHWM=3066 MB  shard=0
```

Kök neden tek satır: `ai/noema_v3_upload_trainer.lir:255`

```
let main_buf = nv3_ut_read_file_whole(in_txt, len_box)
```

Adım 4 Faz C'nin `read_file_cap` → `read_file_whole` değişikliği **sessiz
kırpmayı** kaldırdı (doğru), ama corpus'un tamamını RAM'e okumaya devam ediyor.
SoA yolu (`nv3_stream_pack_shards`, satır 321) 1 MiB pencereyle akıyor ve
bellekten bağımsız; **grafik/NPG yolu ise `main_buf` üzerinden gidiyor** ve
RSS corpus boyutuyla doğrusal büyüyor:

| corpus | wall | peak RSS | MB RSS / MB corpus |
|---|---|---|---|
| 8 MB | 8,3 s | 52,8 MB | 6,6 |
| 64 MB | 69,8 s | 417,1 MB | 6,5 |
| 600 MB | **84,1 s → SIGKILL** | **3066 MB** | — (duvar) |

Ölçülen eğilim 600 MB için ~3,9 GB öngörüyordu; toplam RAM 3939 MB, swap 0.
**Bu bir kırpma değil, sessiz bir çökme:** ne `ok=0` zarfı ne hata kodu
üretiliyor, süreç kernel tarafından öldürülüyor ve 0 shard yazılıyor.

### 6.3 Parçalı koşu: 600 MB'ın tamamı kayıpsız işlendi

Corpus 8 × ~75 MB parçaya bölündü (doc sınırında, `--parts 8`) ve her parça
ayrı koşu olarak işlendi. **8/8 `exit=0`, `ok=1`:**

| parça | wall | peak RSS | topics | soa_docs | corpus_bytes | shard | SoA MB |
|---|---|---|---|---|---|---|---|
| part00 | 90,0 s | 489 MB | 126.666 | 126.666 | 75.000.485 | 72 | 454 |
| part01 | 96,0 s | 489 MB | 126.975 | 126.975 | 75.000.259 | 72 | 454 |
| part02 | 90,0 s | 489 MB | 126.890 | 126.890 | 75.000.519 | 72 | 454 |
| part03 | 87,0 s | 489 MB | 126.875 | 126.875 | 75.000.078 | 72 | 454 |
| part04 | 87,0 s | 489 MB | 126.821 | 126.821 | 75.000.527 | 72 | 454 |
| part05 | 90,0 s | 489 MB | 127.097 | 127.097 | 75.000.740 | 72 | 454 |
| part06 | 87,0 s | 489 MB | 126.902 | 126.902 | 75.000.468 | 72 | 454 |
| part07 | 90,0 s | 489 MB | 126.903 | 126.903 | 74.997.294 | 72 | 454 |
| **TOPLAM** | **717 s (12 dk)** | **489 MB** | **1.015.129** | **1.015.129** | **600.000.370** | **576** | **3633** |

| denetim | sonuç |
|---|---|
| doc kaybı | **0** (corpus 1.015.129 doc → `topics` 1.015.129 → `soa_docs` 1.015.129) |
| bayt kaybı | **0** (`corpus_bytes` toplamı = üretilen 600.000.370 B) |
| `ingest_loss` | **0** (8/8) · `ingest_flags=24` (8/8 aynı: büyüme bayrakları, kayıp değil) |
| `anti_verbatim_audit_ok` | **1** (8/8) |
| `atoms` | **7318** (8/8 aynı — havuzla sınırlı, corpus boyutuyla büyümez) |
| `npg_steps` | **16** (8/8 aynı — bkz. 6.4: veri miktarından bağımsız sabit) |
| SoA genişleme | **6,06×** (600 MB metin → 3633 MB SoA: stream 1×, prov 1×, weight 4× f32, reset 1/8×, docs.idx 32 B/doc) |

### 6.4 Asıl sınır: derin model eğitimi 600 MB'a hiç ulaşmıyor

**(a) Upload trainer'ın derin eğitimi sabit 768 bayt.**
`ai/noema_v3_upload_trainer.lir:350-359`:

```
let win_len: i64 = 48
let target_steps: i64 = 16
while st < target_steps {
    w_off = (st * 97) % (main_len - win_len - 1)
    ... nv3_ek_hnb_fwd_bwd(m, batch, 1)          // t_len = 48
        nv3_trainer_apply_grads(tr, 0.015, 2.0)  // lr sabit, clip 2.0
```

16 adım × 48 bayt = **768 bayt**. 8 parçada toplam **6144 bayt**, yani 600 MB'ın
**%0,001'i** derin model eğitimine girdi. `target_steps` ve `win_len` corpus
boyutuna, doc sayısına veya bayt sayısına bağlı değil; 8 MB'da da 64 MB'da da
600 MB'da da `npg_steps=16` ölçüldü. Isınma için
`checkpoints/noema_v3_promoted.npg3` yükleniyor (`let _warm = ...`, dönüş
değeri **kullanılmıyor**).

**(b) Gerçek shard hacmi üzerinde eğitim: bellek duvarı + süper-lineer maliyet.**
`ai/noema_v3/perf/soa_deep_step.lir` (yeni) tek bir `nv3_trainer_run_soa` adımını
(fwd+bwd+PreOpt) ölçüyor:

| shard | t_len | adım süresi | **ms/bayt** | peak RSS | logits tahsisi | sonuç |
|---|---|---|---|---|---|---|
| locked train_soa | 645 | 193 ms | 0,2995 | küçük | 1 MB | `ok=1 bpb=7.987905` |
| probe (400 KB corpus) | 392.001 | **347,1 s** | **0,8854** | **2421 MB** | 766 MB | `ok=1 read=670 accepted=670 rejected=0 bpb=7.987754` |
| 600 MB koşusunun shard_0'ı | 1.027.478 | — | — | **3504 MB → SIGKILL** | **2104 MB** | **exit=-9, 56 s** |

İki sonuç:

1. **Maliyet süper-lineer.** Bayt başına 0,30 ms → 0,89 ms (t_len 608× büyüyünce
   ~3×). 600 MB'lık tek pass bu katsayıyla `600e6 × 0,8854 ms ≈ 531.000 s`
   = **~147 saat (6 gün)**, ve katsayı büyümeye devam ettiği için bu **iyimser**.
2. **`logits = t_len × 256 × 8` materyalizasyonu 1 MiB shard'da 2,1 GB**
   (`noema_v3_trainer.lir:192`), toplam ~3,5 GB peak → swap'sız 3,9 GB host'ta
   OOM-kill. Yani **pack tarafının ürettiği shard'lar train tarafında
   yüklenemiyor**: `NV3_UT_STREAM_CHUNK = 1 MiB` (upload_trainer:21) ile
   `nv3_soa_load(dir, 1048576)` (trainer.lir:176) aynı sayıya ayarlı, ama ölçülen
   `stream.bin = 1.027.479 B` (chunk + sınırını aşan doc'un tamamı taşınıyor) ve
   bunun logits faturası host RAM'inin %54'ü.

**(c) Derin eğitim CLI'si 600 MB'ı hiç görmüyor.**
`ai/noema_v3_train_cli.lir:312-314` yolları sabit:
`ai/noema_v3/corpus_locked/{train,dev,test}_soa` = **646 B / 6 doc**. 576 shard'lık
3,6 GB SoA çıktısı hiçbir eğitim yolunda tüketilmiyor.

### 6.5 Sınır ve kırpma envanteri (kod kanıtlı)

| # | konum | sınır/kırpma | davranış | 600 MB'da ölçülen |
|---|---|---|---|---|
| 1 | `upload_trainer.lir:255` `read_file_whole` | corpus RAM'e tam okunur | **sessiz çökme (OOM-kill)** | peak 3066 MB → `exit=-9`, 0 shard |
| 2 | `upload_trainer.lir:350-359` | `target_steps=16`, `win_len=48` | sabit, veriye köre | **768 B/parça = %0,001** |
| 3 | `trainer.lir:176` `nv3_soa_load(dir, 1048576)` | shard başına 1 MiB | **fail-closed** (`soa.lir:86-89`: `total > max_bytes → return 0`) | 1.027.479 B shard sığdı (%98) |
| 4 | `trainer.lir:192` `logits = t_len*256*8` | bellek = 2048 B/bayt | **OOM-kill** | 392 KB→2421 MB ✓; 1 MiB→3504 MB ✗ |
| 5 | `preopt.lir:58-67` `nv3_preopt_clip_scale` | **global L2 gradyan kırpma** `max_norm=2.0` | `scale=max_norm/(gnorm+1e-12)`; NaN/Inf → `-1.0` | kırpma VAR (train_cli `lr, 2.0`; upload_trainer `0.015, 2.0`) |
| 6 | `trainer.lir:108-118` `apply_grads` | non-finite gradyan | gradyanlar sıfırlanır, **adım sessizce atlanır** (sayaç yok) | telemetri boşluğu |
| 7 | `upload_trainer.lir:181` | SHA-256 için 32 MiB cap | **fail-closed** ("never publish a digest computed over a prefix", giriş atlanır) | kök neden: artımlı `@sha256` yok |
| 8 | `upload_trainer.lir:272` | bridge scaffold 256 KiB cap | **sessiz kırpma** (`read_file_cap` ayırt edilemez) | kullanılmadı (`-`) |
| 9 | `stream_ingest.lir:131` | chunk'tan büyük doc | **fail-closed** `NV3_STREAM_ERR_DOC_TOO_LARGE` (doc bölünmez/kaybolmaz) | 0 olay |
| 10 | `stream_ingest.lir:107-110` | `@mkdir` tek seviye, `_mkroot` dönüşü kontrolsüz | hata **`NV3_STREAM_ERR_PACK(4)`** olarak görünür (yanıltıcı teşhis; veri kaybı yok) | ölçüldü: iç içe `out_soa` yolunda 5/8 parça `exit=1`, `ok=0` |
| 11 | `NV3_UT_STREAM_CHUNK=1 MiB` ↔ #3 | pack/train eşleşmesi kırılgan | doc taşması 21 KB'ı aşarsa shard **eğitilemez** | pay sadece %2 |
| 12 | `train_cli.lir:312-314` | sabit `corpus_locked` yolları | büyük SoA çıktısı tüketilmez | 646 B / 6 doc |
| 13 | `ek_hnb.lir:8,42` | `NV3_VOCAB_UTF8=256`, `NV3_NUM_SLICES=30`, 8828 param | model kapasitesi veriyle ölçeklenmez | 8/8 aynı |
| 14 | grafik sözlüğü | `atoms=7318` | **havuzla** sınırlı, corpus boyutuyla değil | 8/8 aynı |
| 15 | VM backend | 1 GiB heap penceresi (`@free` geri almaz) | 1500 doc OK / 2000 doc OOM | native kullanıldı |
| 16 | `build_large_pretrain_corpus.py` | `MAX_TOPIC_BYTES=10_000` | doc üretiminde kırpma | yeni üreticide yok (doc ~591 B) |

**Kırpma var mı? Üç ayrı cevap:**
*Veri girişinde* hayır — 1.015.129 doc'un ve 600.000.370 baytın **tamamı** işlendi,
`ingest_loss=0`, tavan aşımları fail-closed. *Model eğitiminde* evet, hem de sert:
sabit 16 × 48 bayt pencere, 1 MiB shard tavanı, shard başına 2,1 GB logits ve
600 MB için ~147 saatlik süper-lineer maliyet. *Bellek sınırında* ise kırpma değil
**sessiz çökme** var: `read_file_whole` + swap'sız 3,9 GB → OOM-kill, zarf/exit
kodu üretmeden.

### 6.6 Ölçek merdiveni (ne kadarı gerçekten mümkün)

| hedef | durum | kanıt |
|---|---|---|
| 600 MB → SoA shard (ingest) | **✓ yapıldı, kayıpsız** | 8/8 `ok=1`, 576 shard, 3633 MB, 12 dk, 489 MB RSS |
| 600 MB → grafik/n-gram istatistikleri | **✓ yapıldı** | `forbidden_4grams≈1,19 M/parça`, `trigrams≈598 k/parça` |
| 600 MB → derin NPG-v3 eğitimi | **✗ 6144 B girdi** | `target_steps=16 × win_len=48` |
| 600 MB → shard'lar üzerinde derin eğitim | **✗ imkânsız (bu host)** | 1 MiB shard OOM-kill; tam pass ~147 saat |
| ≤ 392 KB shard → derin eğitim | **✓ çalışıyor** | 347 s, 2421 MB, `ok=1 bpb=7.987754` |

### 6.7 Sırayla öneriler (hepsi ölçülmüş sınırlara dayanıyor)

1. **`target_steps`/`win_len`'i veriye bağla** (argv veya corpus boyutundan
   türetilen) — 600 MB'ın %0,001'i yerine gerçek bir pretraining pass'ı. En
   yüksek değer/en düşük risk: pencere ve adım sayısı zaten parametrik, sadece
   sabitlenmiş.
2. **logits'i chunk'la** (`trainer.lir:192`): 2 GB'lık tek tahsis yerine
   32-64 KiB'lık dilimler hâlinde fwd/bwd. 1 MiB shard'ı eğitilebilir yapar ve
   600 MB'ın önündeki bellek duvarını kaldırır.
3. **`read_file_whole` yerine streaming grafik ingest** (6.2): SoA yolu zaten
   akıyor; grafik yolu da `@pread` pencereleriyle akarsa 600 MB tek koşuda
   çalışır (RSS ~chunk).
4. **`_mkroot` dönüşünü kontrol et** (6.5 #10) ve gerçek hata kodunu döndür:
   `NV3_STREAM_ERR_MKDIR`. Yanıltıcı `PACK(4)` teşhisi bu koşuda 5 parçayı
   çöpe attı.
5. **Gradyan kırpma/adım atlama telemetrisi** (6.5 #5-6): `clipped_steps`,
   `skipped_nonfinite_steps` sayaçları zarfa eklensin; şu an bir adımın
   atlandığını dışarıdan görmek imkânsız.
6. **Artımlı `@sha256`** (6.5 #7): 32 MiB cap'in kök nedeni, Bölüm 4'te de açık iş.

### 6.8 Tekrar üretim

```
# 1. corpus (deterministik; --parts N doc sınırında böler)
python3 ai/noema_v3/build_pretrain_corpus_at_scale.py \
    --pool-file ai/noema_v3/pretrain_pool_snapshot.txt \
    --out /tmp/parts/corpus.tr.txt --target-bytes 600000000 --parts 8

# 2. pretraining (parça başına; stdin: in_txt bridge out_npg3 out_nv3g progress out_soa)
./zig-out/bin/lir build -O2 ai/noema_v3_upload_trainer.lir --backend=native -o /tmp/ut
printf '%s\n' /tmp/parts/corpus.tr.part00.txt - /tmp/p0.npg3 /tmp/p0.nv3g - /tmp/soa0 \
  | /tmp/ut        # out_soa'nın ÜST dizini önceden var olmalı (bkz. 6.5 #10)

# 3. derin adım maliyeti (shard başına fwd+bwd+PreOpt)
./zig-out/bin/lir build ai/noema_v3/perf/soa_deep_step.lir -O2 --backend=native -o /tmp/sds
/tmp/sds /tmp/soa0/shard_0 1     # SOA_BYTE_STEPS * 2048 = istenen logits baytı
```

## 7. İki üretim düzeltmesi: corpus'a bağlı adım bütçesi + dilimli logits (2026-11-29)

Bölüm 6.5 iki sert duvar saymıştı: (#2) derin eğitim corpus boyutundan bağımsız
`target_steps=16 × win_len=48` = **768 bayt** ile sınırlıydı ve (#4) `nv3_trainer_run_soa`
logits'i tek blokta `t_len × 256 × 8` bayt olarak ayırdığı için 1 MiB shard ~2,1 GB
isteyip sessizce OOM-kill oluyordu. İkisi de üretim kodunda düzeltildi ve ölçüldü.
Bu bölüm yalnız gerçek ölçüm içeriyor; tahmin olan her yer "doğrulanmadı" diye işaretli.

### 7.1 Kod düzeyinde ne değişti

| Dosya | Değişiklik | Geriye uyum |
|---|---|---|
| `ai/src/noema_v3/noema_v3_ek_hnb.lir` | `nv3_ek_hnb_fwd_bwd_acc(m, batch, do_backward, zero_grads)` eklendi; gradyan sıfırlama `zero_grads`'e bağlandı | `nv3_ek_hnb_fwd_bwd` artık `zero_grads=1` ile çağıran ince bir sarmalayıcı → eski davranış bit-özdeş |
| `ai/src/noema_v3/noema_v3_trainer.lir` | `nv3_trainer_apply_grads_tele(..., tele: *f64)` — kırpma telemetrisi (4 × f64) | `nv3_trainer_apply_grads` sarmalayıcı, `tele = 0 as *f64`; dönüş değeri semantiği değişmedi (`scale_mt.lir:483` hâlâ `!= 1` kontrol ediyor) |
| `ai/src/noema_v3/noema_v3_trainer.lir` | `nv3_trainer_run_soa_chunked(...)` + `Nv3ChunkCtl { chunk_rows, step_per_chunk, max_rows, stats, tele }` | `nv3_trainer_run_soa` olduğu gibi duruyor; `soa_deep_step` legacy modu aynı sayıları basıyor |
| `ai/noema_v3_upload_trainer.lir` | Paketlenen shard'ları **geri okuyan** derin pass; `win_len`/`target_steps` corpus'a bağlı; stdin 7./8. opsiyonel satır; 420 s duvar-saati muhafızı; 18 yeni transkript anahtarı | 6 satır gönderen mevcut çağıran (`server.mjs:739`) değişmeden çalışıyor; `nv3_ut_next_line` giriş tükenince `""` döndüğü için eksik satır = varsayılan |
| `ai/noema_v3/perf/soa_deep_step.lir` | `[chunk_rows] [step_per_chunk] [max_rows]` argümanları + dilim/kırpma telemetrisi | Argümansız çağrı legacy yolu koşuyor |

İki tasarım notu dürüstlük açısından önemli:

- **Dilimleme bağlamı kısaltır.** Her dilim kendi nedensel bağlamına sahip (ilk satırında
  reset zorunlu), yani model shard'ın tamamı yerine en çok `chunk_rows` bayt geçmiş görür.
  Bu, sınırsız bağlam yerine sınırlı bellek seçen bilinçli bir ödünleşim.
- **Adım modu bpb telemetrisini belirler.** `step_per_chunk=1` her dilimde bir optimizasyon
  adımı atar (shard içinde öğrenme görünür); `step_per_chunk=0` dilimleri `m.grads` içinde
  biriktirip tek adım atar (`run_soa`'nın "shard başına bir derin adım" şekli korunur).
  Birikim, çekirdekteki `dwp[idx] = dwp[idx] + …` yazımı sayesinde matematiksel olarak
  gerçek bir mini-batch'tir (`noema_v3_kernels.lir:181`).

### 7.2 Eşdeğerlik kapısı: regresyon yok

| Koşu | Sonuç |
|---|---|
| Legacy, locked `train_soa` (645 satır) | `SOA_BPB=7.987905` — değişiklik öncesi referansla **bit-özdeş** |
| `chunk_rows=4096 ≥ t_len` → tek dilim | `SOA_BPB=7.987905`, `SOA_SLICES=1`, `SOA_ROWS_UNTRAINED=0` — **bit-özdeş** |
| `chunk_rows=32, step_per_chunk=0` (21 dilim, birikimli) | merged `SOA_BPB=7.98785` vs `7.987905`; fark 5,5e-5 ve tamamı 21 dilim sınırında kısalan bağlamdan |
| Üretim corpus'u (19.620 B), HEAD binary vs yeni binary | Mevcut **tüm** anahtarlar birebir aynı (`ok, topics, atoms, bigrams, trigrams, forbidden_*, soa_docs, corpus_bytes, ingest_loss, anti_verbatim_audit_ok, probe_emitted_bytes`); yalnız `npg_steps` 16→80 ve yeni `deep_*`/`window_*` anahtarları eklendi |
| `noema_v3_train_cli` `/tmp/gate.npg3 20 8` (36 optimizasyon adımı, hepsi artık `_tele` sarmalayıcısından geçiyor) | `train_bpb_init=7.987905 train_bpb_final=5.959565`, `dev 7.983638 → 6.11168`, `test 7.983105 → **6.083383**`, `q5_heldout_bpb=6.083383`, `all_splits_bpb_improved=1`, `q_gate_pass=1`, `trained_steps=36` — §10.3'teki kayıtlı referansla **bit-özdeş** |
| `trainer.lir`/`ek_hnb.lir`'i içe aktaran 6 downstream binary | `train_cli`, `promote_cli`, `infer_cli`, `phase9_bench_cli`, `chat_backend`, `scale_mt` — hepsi `-O2 --backend=native` ile temiz derlendi |
| Kapılar | `zig build test` exit=0 · `ai/run_tests.py` **222/222** |

Kırpma telemetrisi ilk adımda bile boş dönmedi: locked shard'da
`SOA_GRAD_NORM_SQ=355002.82`, `SOA_CLIP_SCALE=0.003357` → **ilk adım ~298× kırpılmış**.
Bu, 6.5 #5'in sayısal kanıtı: kırpma hep vardı, sadece görünmüyordu.

### 7.3 Duvar kalktı mı: gerçek 1 MiB shard üzerinde önce/sonra

Denek, 8 MB kanıt koşusunun kendi ürettiği `shard_0` (`stream.bin = 1.026.688 B`),
yani üretim hattından çıkan gerçek bir shard.

| Yol | Çıkış | Süre | Tepe RSS | Logits | Eğitilen satır | bpb ilk → son |
|---|---|---|---|---|---|---|
| Legacy (dilimsiz, `nv3_trainer_run_soa`) | **`EXIT=-9` OOM-kill** | 54,5 s | **3773,3 MB** | 2005 MiB istendi | 0 | — |
| Dilimli (`chunk_rows=32`, bütçe yok) | **`EXIT=0 OK`** | 811,9 s | 1346,8 MB | **65536 B** | **1.026.687 (tamamı, `ROWS_UNTRAINED=0`)** | **7,989165 → 2,329877** |

32084 dilim, 32084 optimizasyon adımı, `SOA_BAD_SLICES=0`, `SOA_SKIPPED_NONFINITE_STEPS=0`,
`SOA_CLIPPED_STEPS=32084` (hepsi kırpıldı), merged bpb 3,303695.
**1 MiB shard artık eğitilebilir**; 6.5 #4'teki duvar kalktı.

**Dürüst düzeltme:** 6.5 #4 bu duvarı yalnız logits'e bağlamıştı. Ölçüm iki bileşen
gösteriyor: 2005 MiB logits **+** satır başına ~1,08 KB çağrı-başı bellek tutulması
(1 MiB shard için ~1,1 GB) ≈ 3,1 GB → ölçülen 3773,3 MB tepe. Yani duvarın yarısı
logits değildi ve dilimleme ikisini birden küçülttüğü için işe yaradı (bkz. 7.4).

### 7.4 Yeni bulgu: çağrı başına ~1,08 KB/satır kalıcı bellek (kök neden bulundu ve düzeltildi: bkz. Bölüm 8)

Dilimli koşunun tepesi 64 KiB'lık dilime rağmen 1346,8 MB oldu. Sebep dilimleme değil:
tutulma `nv3_ek_hnb_fwd_bwd` **çağrı sayısı** ile lineer büyüyor ve legacy yolda da var.

| Ölçüm | Dilim/çağrı sayısı | Tepe RSS | Çağrı başına |
|---|---|---|---|
| Legacy, locked shard, `steps=1` | 1 | 4,8 MB | — |
| Legacy, locked shard, `steps=50` | 50 | 38,2 MB | **696 KB** (645 satır → 1,08 KB/satır) |
| Legacy, locked shard, `steps=64` | 64 | 47,7 MB | 683 KB |
| Dilimli, 19 KB shard, `chunk=32` | 512 | 22,6 MB | 45,1 KB (32 satır → 1,41 KB/satır) |
| 8 MB koşu, tavan 512 KiB satır | 16384 | 717,1 MB | 44,8 KB |
| 8 MB koşu, tavan 192 KiB satır (gönderilen) | 6144 | 295,4 MB | 49,2 KB |
| Dilimli, 1 MiB shard, `chunk=32` | 32084 | 1346,8 MB | 43,0 KB |

Tutulma dilim boyutuyla da ölçekleniyor: aynı 16384 satırlık bütçede `chunk=256` →
315 KB/dilim, `chunk=2048` → 3200 KB/dilim. Yani maliyet ≈ satır × ~1,08-1,56 KB,
çağrı başına.

**Kök neden bulundu ve düzeltildi (Bölüm 8).** Yukarıdaki iki adayın ikisi de ölçümle
**aklandı**: (a) eğitim yolundaki her fonksiyonda `@malloc`/`@free` sayıları ve serbest
bırakılan *isim kümeleri* dengeli, koşullu bloklardaki `@free`'ler de gerçekten
çalışıyor; (b) allocator değil — 76 slot / 11 farklı boyut / ~2,2 MB turluk bir karışımı
400 tur ayırıp serbest bırakan prob 10,16 → 10,09 MB ile düz kaldı ve C backend (gerçek
libc `malloc`/`free`) aynı iş yükünde native'den **daha çok** büyüdü.

Tutulma dil düzeyindeydi: `S { ... }` struct literal'i `@malloc` + alan yazımlarına
iniyor ve **dilde o bloğu serbest bırakan hiçbir şey yok**. Geri-yayılım yolu satır
başına `Nv3LinearGrad`/`Nv3SwiGluBuf`/`Nv3SwiGluGrad`, seviye başına
`Nv3LevelSpec`/`Nv3HierBwdCtx`/`Nv3HaibSeq` kurduğu için ~1,08 KB/satır tam olarak
buna karşılık geliyor. Düzeltme derleyicide (`freeProvenLocalStructs`), ölçümler ve
kalite kapıları Bölüm 8'de. Bu tablodaki sayılar düzeltmeden **önce** ölçüldü ve
olduğu gibi bırakıldı: 32084 dilim 1,3 GB, 100 bin dilim ~4 GB olur ve bu makinede
(3939 MB RAM, swap 0) OOM-kill'e giderdi.

### 7.5 8 MB kanıt koşusu (istenen küçük kanıt)

Corpus: `build_pretrain_corpus_at_scale.py --target-bytes 8388608 --seed 20261129
--pool-file ai/noema_v3/pretrain_pool_snapshot.txt` → **8.389.289 B, doc=14217,
tekrar eden doc=0, sha256 `8bb23e850a13dfa2…`**, havuz 2034 benzersiz cümle (47× tekrar).
Koşu: üretim protokolü, yani **6 satırlık stdin ve hiçbir override yok**.

| Ölçülen | Değer |
|---|---|
| Çıkış / süre / tepe RSS | `ok=1`, `EXIT=0`, **314,2 s**, 295,4 MB |
| **Veri kaybı** | `soa_docs=14217` = üretilen doc; `corpus_bytes=8389289` = üretilen bayt; `ingest_loss=0`; 9 shard paketlendi |
| **Öğrenme (bpb düşüşü)** | `deep_bpb_first=5,895405` → `deep_bpb_last=3,679731` |
| **Kırpma telemetrisi** | `deep_clipped_steps=6144` / `deep_optimizer_steps=6144` (hepsi kırpıldı), `deep_skipped_nonfinite_steps=0`, son adım `grad_norm_sq=21714,28`, `clip_scale=0,013572` |
| Dilimleme | `deep_chunk_rows=32`, `deep_logits_bytes=65536` (64 KiB), `deep_slices=6144`, `deep_bad_shards=0` |
| Dürüst bütçe muhasebesi | `deep_bytes=196608` = corpus'un **%2,34'ü**; `deep_rows_untrained=830079`; `deep_deadline_stop=0` |
| Pencere yolu | `window_bytes` 768 → **16384** (21×); `win_len=256`, `window_steps=64` |
| Model yolu | `npg_steps=6208` (6144 derin + 64 pencere), eskiden 16 |

Eski durumla karşılaştırma: aynı corpus'ta derin eğitime giren bayt **768 → 196.608 (256×)**,
optimizasyon adımı **16 → 6208 (388×)**, ve bunların hepsi transkriptte doğrulanabilir.

### 7.6 Ölçümün değiştirdiği karar: zaman-aşımı kalibrasyonu

İlk kalibrasyon tavanı 512 KiB satırdı ve 8 MB koşusu **1104,3 s** sürdü (tepe 717,1 MB,
`deep_bpb 5,895405 → 3,630165`, 16384 adım). Bu, `server.mjs`'in varsayılan
`TRAIN_TIMEOUT_MS = 600000` değerini **aşıyor**: üretim işi kendi zaman aşımıyla
ölürdü. Tavan bu yüzden ölçüme göre 192 KiB satıra indirildi ve 420 s'lik bir
duvar-saati muhafızı eklendi (`NV3_UT_DEEP_DEADLINE_MS`); muhafız shard sınırında
çalışır, koşan bir dilimi kesmez ve stdin 7. satırı ile bütçe elle verildiğinde
devre dışı kalır (bilinçli override'ı engellememek için).

Satır maliyeti sabit değil, bu da kalibrasyonun neden en kötü ölçüme dayandığını gösteriyor:

| Bağlam | ms/satır |
|---|---|
| 19 KB corpus, warm-start, süreç içi | 0,78-0,81 |
| 8 MB corpus, warm-start, süreç içi (717 MB grafik bellekte) | **2,10** |
| 19 KB shard, taze init, standalone | 0,30 |
| Aynı 1024 satır: taze init standalone / warm-start süreç içi | 292 ms / ~800 ms → **2,7×** |

Warm-start ile taze init arasındaki 2,7× farkın mekanizması **izole edilmedi**
(adaylar: değer aralığına duyarlı `nv3_exp`/`nv3_log` yakınsaması, denormal sayılar,
süreç içi önbellek baskısı). Rapor uydurma sebep yazmıyor; sayıyı olduğu gibi veriyor.

### 7.7 Dilim boyutu seçimi: ölçüm

Aynı 16384 satırlık bütçe, 19.008 satırlık shard, taze init:

| `chunk_rows` | Logits dilimi | Dilim | Süre | Tepe RSS | `bpb_first → bpb_last` |
|---|---|---|---|---|---|
| **32 (gönderilen)** | **64 KiB** | 512 | 4,9 s | 22,6 MB | 8,003991 → **3,117230** |
| 256 | 512 KiB | 64 | 4,6 s | 20,2 MB | 7,981398 → 4,799599 |
| 2048 | 4 MiB | 8 | 5,5 s | 29,0 MB | 7,987388 → 7,595906 |
| 0 = legacy, bütçesiz (19008 satır) | 38,9 MB | 1 | 6,4 s | 118,4 MB | 7,988106 (tek adım) |

İki sonuç: (1) sabit satır bütçesinde dilim boyutu duvar saatini neredeyse
değiştirmiyor (4,6-5,5 s), yani küçük dilimlerin hız bedeli yok; (2) bpb'yi belirleyen
şey **adım sayısı** — 512 adım 3,117'ye inerken 8 adım 7,596'da kalıyor. Küçük dilim
aynı bütçeden daha çok adım çıkarıyor ve tepe RSS'i düz tutuyor. Bu yüzden varsayılan
32 satır = 65536 B, yani onaylanan 32-64 KiB aralığının üst sınırı.

### 7.8 Ne kaldı (dürüst kapanış)

1. **600 MB'ın tamamı hâlâ eğitilmiyor.** Gönderilen tavan 192 KiB satır = 600 MB'ın
   %0,03'ü. Tam derin pass ~147 saat (6.4) ve 7.4'teki çağrı-başı tutulma eklenince
   tek süreçte bellek olarak da mümkün değil.
2. **Çağrı başına ~1,08 KB/satır tutulmanın kök nedeni bulunmadı** (7.4). En yüksek
   öncelikli kalan iş bu; dilimleme duvarı kaldırdı ama sızıntıyı kaldırmadı.
3. `deep_shards=1`: bütçe ilk shard içinde tükendiği için 9 shard'ın 8'i hiç okunmadı.
   Bütçe shard'lar arasında döndürülmüyor (round-robin değil).
4. 6.5 #1 (`read_file_whole`, corpus tam RAM'e) ve 6.5 #3 (`nv3_soa_load` 1 MiB tavanı)
   olduğu gibi duruyor: 8 MB koşusunun 295 MB tepesi hâlâ corpus'un belleğe
   alınmasından geliyor.
5. `promoted.npg3` warm-start'ının dönüş değeri hâlâ kullanılmıyor (`let _warm = …`);
   yüklenemezse koşu sessizce taze init ile devam ediyor.

### 7.9 Tekrar üretim

```bash
export PATH=/tmp/zigbin:$PATH          # ziglang 0.13.0
./zig-out/bin/lir build -O2 ai/noema_v3/perf/soa_deep_step.lir --backend=native -o /tmp/sds
./zig-out/bin/lir build -O2 ai/noema_v3_upload_trainer.lir   --backend=native -o /tmp/ut

# Kapı 1 — bit-özdeşlik (beklenen: SOA_BPB=7.987905, iki yolda da)
/tmp/sds ai/noema_v3/corpus_locked/train_soa 1                # legacy
/tmp/sds ai/noema_v3/corpus_locked/train_soa 1 4096 1         # tek dilim

# Kapı 2 — 1 MiB shard'da duvar (legacy ölür, dilimli yaşar)
python3 ai/noema_v3/build_pretrain_corpus_at_scale.py --target-bytes 8388608 --seed 20261129 \
    --pool-file ai/noema_v3/pretrain_pool_snapshot.txt --out /tmp/corpus8mb.txt
mkdir -p /tmp/p8/soa
printf '%s\n' /tmp/corpus8mb.txt ai/noema_v3/prod_bridge_scaffold.tr.txt \
    /tmp/p8/o.npg3 /tmp/p8/o.nv3g /tmp/p8/prog.bin /tmp/p8/soa | /tmp/ut
/tmp/sds /tmp/p8/soa/shard_0 1                                # EXIT=-9, tepe ~3773 MB
/tmp/sds /tmp/p8/soa/shard_0 1 32 1 0                         # EXIT=0, ~812 s, bpb 7,989 -> 2,330

# Kapı 3 — çağrı başına tutulma (beklenen: 4,8 / 38,2 / 47,7 MB)
/tmp/sds ai/noema_v3/corpus_locked/train_soa 1
/tmp/sds ai/noema_v3/corpus_locked/train_soa 50
/tmp/sds ai/noema_v3/corpus_locked/train_soa 64               # harness 64 adımda sınırlı
```

## 8. Eğitim belleğinin kök nedeni: struct literal'i bedava değil (2026-11-29)

§7.4'te ölçülen "çağrı başına ~1,08 KB/satır kalıcı bellek"in nedeni bulundu, derleyicide
düzeltildi ve eğitim kalitesi bit-özdeş kaldı. Bu bölüm kanıt zincirini, düzeltmeyi ve
önce/sonra ölçümlerini içeriyor.

### 8.1 Bulgu: struct literal'i bir heap bloğu ve onu kimse bırakmıyor

`ir_gen.zig`'de `.struct_init` şu IR'ı üretiyor (`-O2`, `--emit-ir`, 3 alanlı bir struct
için döngü gövdesi):

```
B4:
  [0] v39 = call_malloc (args=1)     ; <- struct literal'in bloğu (const 24 bayt)
  [1] *(v39 + 0) = v2                ; alan yazımları
  [2] *(v39 + 8) = v2
  [3] *(v39 + 16) = v2
  [4] v46 = call use_it(2 args)      ; struct değeri = bloğun adresi
```

Aynı `main`'de 4 `call_malloc` ve yalnızca 2 `call_free` vardı: ikisi kullanıcının yazdığı
`@free(buf)`/`@free(ob)`. **Struct literal'leri için tek bir `@free` yok** — dilde struct
değerinin yıkıcısı (destructor) ya da bırakma sözdizimi yok, dolayısıyla her
*çalıştırma* bir bloğu sürecin sonuna kadar tutuyor. Döngü içinde kurulan struct sayısı
kadar blok birikiyor.

Eğitim yolunda bu, satır başına 3-4 struct demek: `nv3_ek_hnb_top_fwd_bwd`'nin satır
döngüsü `Nv3LinearGrad` (3 alan) + `Nv3SwiGluBuf` (3) + `Nv3SwiGluGrad` (7) kuruyor,
`nv3_swiglu_backward` çağrı başına `Nv3LinearGrad`×3, `hier_bwd`/`level_run` ise
`Nv3LevelSpec`/`Nv3LevelGradSpec`/`Nv3HierBwdCtx`/`Nv3HaibSeq`/`Nv3HaibSeqGrad` kuruyor.

### 8.2 Kanıt zinciri: ne elendi, ne kaldı

Ölçüm yöntemi hep aynı: ayrı süreçte tek çocuk, `getrusage(RUSAGE_CHILDREN).ru_maxrss`
(birikimli ölçüm yapan `rss.py`/`bisect.py` kullanılmadı).

| # | Şüpheli | Prob | Sonuç |
|---|---|---|---|
| 1 | native slab allocator'ı serbest bloğu yeniden kullanmıyor | 76 slot / 11 boyut / ~2,2 MB tur ×400 | **aklandı**: 10,16 → 10,09 MB düz |
| 2 | struct'ı değerle geçirme tahsis ediyor | 6 ve 17 alanlı struct ×200.000 çağrı | **aklandı**: 10,08 / 10,09 MB düz |
| 3 | iç içe yaşam ömrü (dış 1,8 MB tutarken iç 645×672 B) | `nest_probe.lir` gerçek boyutlarla ×400 | **aklandı**: 10,18 → 10,20 MB düz |
| 4 | koşullu bloktaki `@free` codegen'de düşüyor | `cond_free.lir` (gerçek yapı birebir) ×400 | **aklandı**: üç mod da düz |
| 5 | kuyruk `@free` (inline edilmeyen fonksiyonun son deyimi) üretilmiyor | `tail_free.lir` 36 blok, 2/5 tampon, 96-672 B ×200.000 | **aklandı**: 4 mod da düz |
| 6 | çekirdeklerden biri sızdırıyor | `mem_bisect.lir` mod 11-15, **1.000 çağrı** | yanıltıcı: hepsi düz göründü |
| 7 | aynı çekirdekler, **200.000 çağrı** | mod 11 / 14 / 12 | **sızıntı göründü**: 111,37 / 50,09 / 13,35 MB |
| 8 | `nv3_linear_backward` ve `nv3_swiglu_forward` kaynaklarında **hiç `@malloc` yok** ama büyüyorlar | — | ortak payda: probun döngüsündeki `let s = Struct{...}` |
| 9 | döngü içi struct kurulumu, kontrollü | `struct_leak.lir` 3 / 7 / 17 alan + 2 kontrol | **kök neden**: 11,5 / 75,8 / 204,3 B/tur; kontroller 0,07 ve 0,42 B/tur |

İki ders: (i) kaynak düzeyinde `@malloc`/`@free` saymak bu sınıfı **hiç** yakalamıyor,
çünkü tahsis dilin kendisinden geliyor; (ii) 1.000 çağrılık izolasyon testi 0,5 MB'lık
bir sızıntıyı 10 MB'lık tabanın içinde gizliyor — izolasyon ölçümleri en az 50.000-200.000
çağrıyla koşulmalı.

Yan bulgu: `nv3_haib_read_f32_state` / `nv3_haib_write_f32_state`
(`noema_v3_haib.lir:170-211`) dengeli ama **hiçbir yerden çağrılmıyor**; `use_fp32_ckpt`
yolu bunları kullanmıyor (ölü kod, temizlenmedi).

### 8.3 Düzeltme: `freeProvenLocalStructs` (derleyici)

Üç dosya:

* `kor/ir.zig` — `IRInst`'e `struct_alloc: bool = false`: yalnızca struct literal'inin
  `call_malloc`'ında işaretli. Kullanıcı `@malloc`'ı, `array_lit`/`tuple_lit` ve closure
  tahsisleri işaretsiz kalıyor ve bu geçiş onlara **dokunmuyor** (sahiplikleri başka).
* `ir_gen.zig` — `.struct_init` indirmesi işaretleyi koyuyor.
* `kor/opt.zig` — `freeProvenLocalStructs`, `optimize()`'ın en sonunda (son CFG üzerinde)
  koşuyor. Bloğu son kullanımından hemen sonra bırakıyor, ama yalnızca şu dört koşulun
  hepsi kanıtlanırsa:
  1. değerin ve onun `copy`/`phi`/`@ptr_add` takma adlarının **tüm** kullanımları bloğu
     ayıran basic block içinde — böylece `@free` her tahsis için tam bir kez çalışır
     (döngü gövdesinde güvenli olmasını sağlayan bu);
  2. hiçbir kullanım onu `ret` ile döndürmüyor, belleğe ya da başka bir aggregate'e
     yazmıyor, yerel slota park etmiyor, dolaylı/bilinmeyen çağrıya vermiyor;
  3. geçirildiği her fonksiyon argüman tutmuyor — `fnRetainsArgs`, çağrı grafı üzerinde
     parametre slotlarından tohumlanan ve `copy`/`phi`/`ptr_add` ile büyütülen bir
     sabit-nokta;
  4. fonksiyon `STRUCT_ALIAS_MAX_VREGS` (16384) altında, yani kanıt kurulabiliyor.

Ölü bir bloğu bırakmak hesaplanan hiçbir değeri değiştirmediği için sonuçlar bit-özdeş
kalıyor; kanıt yanlış olsaydı runtime'ın freed-chunk cookie'si (use-after-free tuzağı)
bütün backend'lerde bunu hemen yakalardı — test paketi bunu zaten koşuyor.

İlk sürümün ölçülebilir hatası da kayda geçsin: parametre takma-ad kümesi skaler `i64`/`f64`
parametreleri de içerdiği için `while i < n` gibi sıradan bir karşılaştırma "yayınlama"
sayılıyor, neredeyse her callee "argüman tutuyor" işaretleniyor ve struct'lar
bırakılmıyordu. Belirti ayırt ediciydi: tek başına struct probu düzeldi (204,3 → 0,01
B/tur) ama eğitim yolu hiç değişmedi (mod 11: 111,30 MB). `isScalarUseOp` beyaz listesi
(sabitler, skaler aritmetik/karşılaştırma, genişlik ve float dönüşümleri, kontrol akışı,
`copy`/`phi`, işaretçiden *okuma*) ile yayınlama sayılan op'lar artık yalnızca store'lar,
`ret` ve `call_*` builtin'leri.

### 8.4 Ölçümler: önce / sonra

Hepsi ayrı süreçte tek çocuk tepe RSS'i. "Önce" sayıları aynı kaynak, aynı harness ve
geçiş kapatılarak (`zig build` + aynı `lir build`) alındı.

**Üretim yolu — `soa_deep_step`, locked shard (645 satır), A/B:**

| adım | geçiş KAPALI | geçiş AÇIK | adım başına |
|---|---|---|---|
| 1 | 10,09 MB | 10,19 MB | — |
| 50 | **38,20 MB** | **10,12 MB** | 597 KB → ~0 |
| 64 | **47,73 MB** | **9,99 MB** | 597 KB → ~0 |

KAPALI sütunu §7.4'ün kayıtlı tablosuyla birebir aynı (38,2 / 47,7 MB), yani harness
eski ölçümü yeniden üretiyor.

**`mem_bisect.lir`, rows=645, coarse/fine ckpt 16/4, fp32 ckpt açık:**

| mod | aşama | tur | önce | sonra | ACC (önce = sonra) |
|---|---|---|---|---|---|
| 11 | `nv3_swiglu_backward` izole | 200.000 | 111,37 | **10,09** | 0.0 = 0.0 |
| 14 | `nv3_swiglu_forward` izole | 200.000 | 50,09 | **10,12** | 0.0 = 0.0 |
| 12 | `nv3_linear_backward` izole | 200.000 | 13,35 | **10,08** | 0.0 = 0.0 |
| 7 | `top_fwd_bwd` geri yolu | 100 | 35,76 | **10,04** | 357663.94516 = 357663.94516 |
| 9 | `level_run` geri yolu | 100 | 13,46 | **10,12** | 0.0 = 0.0 |
| 10 | `two_level_fwd_bwd` (zaten temizdi) | 100 | 10,11 | 10,06 | 0.0 = 0.0 |
| 2 | tam ileri+geri | 100 | 71,78 | **9,87** | 801.392361 = 801.392361 |
| 2 | tam ileri+geri | 400 | 274,46 | **10,13** | — |
| 3 | tam eğitim adımı (apply dahil) | 100 | 72,28 | **10,09** | 399.196841 = 399.196841 |
| 3 | tam eğitim adımı | 150 / 200 | — | 10,10 / 10,21 | 400.859936 / 401.217635 (iki tekrarda aynı) |
| 1 | yalnız ileri | 100 | 10,13 | 10,08 | 801.392361 = 801.392361 |

**Dil düzeyi prob (`struct_leak.lir`, 200.000 tur):**

| mod | içerik | önce | sonra |
|---|---|---|---|
| 1 | 3 alanlı struct döngüde | 12,30 MB (11,5 B/tur) | **10,17 MB (0,38 B/tur)** |
| 2 | 7 alanlı struct döngüde | 24,55 MB (75,8 B/tur) | **10,21 MB (0,60 B/tur)** |
| 3 | 17 alanlı struct döngüde | 49,07 MB (204,3 B/tur) | **10,21 MB (0,56 B/tur)** |
| 4 | kontrol: struct yok | 10,11 MB (0,07 B/tur) | 10,14 MB (0,23 B/tur) |
| 5 | struct döngü **dışında** bir kez | 10,18 MB (0,42 B/tur) | 10,14 MB (0,23 B/tur) |

Struct'ı bir fonksiyona geçiren şekil (`pass_struct.lir`, 200.000 tur, iki struct/ tur):
**24,55 → 10,16 MB**, `PS_ACC=114400000.0` önce ve sonra birebir aynı.

Ölçüm dürüstlüğü: mod 3 @200 için bir koşuda 1816,82 MB okundu; bu, belgelenmiş birikimli
`RUSAGE_CHILDREN` artefaktının bilinen sabitiydi (1816,80). Aynı ölçüm iki tekrar × üç tur
sayısında 10,10-10,21 MB verdi ve tek okuma reddedildi.

### 8.5 Kalite kapıları: eğitim kalitesi düşmedi

| kapı | beklenen | ölçülen |
|---|---|---|
| locked shard `SOA_BPB` | 7.987905 | **7.987905** (`SOA_OK=1`, `SOA_LOSS_NATS=3543.548054`) |
| `train_cli … 20 8` train | 7.987905 → 5.959565 | **aynı** |
| dev | 7.983638 → 6.11168 | **aynı** |
| test / `q5_heldout_bpb` | 7.983105 → 6.083383 | **aynı** |
| `trained_steps` / `q_gate_pass` / `all_splits_bpb_improved` | 36 / 1 / 1 | **36 / 1 / 1** |
| `zig build test` | exit 0 | **exit 0** (5 yeni geçiş testi dahil) |
| `ai/run_tests.py` | 222 / 0 | **222 / 0** (`-O2`, native + vm + c) |
| downstream binary'ler | derleniyor | 6/6 derlendi (920346, 936282, 841450, 990730, 1201538, 1234426 B) |
| WASM backend | derleniyor | derlendi (6926 B); VM 2000 turda doğru sonuç (`SL_ACC=6000.0`) |

Yeni testler `src/bootstrap/tests.zig`'de: bırakma, `ret` ile geri verilen parametre,
başka bir nesneye yazılan struct, kendi bloğu dışında kullanılan struct ve işaretsiz
kullanıcı `@malloc`'ı (dokunulmamalı).

### 8.6 Ne kaldı (dürüst kapanış)

1. **Struct literal'i hâlâ heap'te.** Düzeltme sızıntıyı kaldırıyor ama tahsis/serbest
   bırakma çiftini değil. Doğrusu bloğu fonksiyon çerçevesinde bir slota koymak
   (`sd.total_size` derleme zamanında sabit) — bu malloc/free trafiğini tamamen siler.
   Dört backend'de codegen değişikliği gerektirdiği için bu turda yapılmadı.
2. **Kaçış kanıtı tek blokla sınırlı.** Kullanımları birden çok bloğa yayılan struct'lar
   (örneğin döngü dışında kurulup döngü içinde kullanılanlar) bırakılmıyor: güvenli taraf,
   ama hâlâ birikme potansiyeli var.
3. **`tuple_lit` / `array_lit` / closure tahsisleri** aynı işareti taşımıyor ve bu geçiş
   onlara bakmıyor. Döngü içinde tuple kuran kod aynı sınıftan etkilenmeye devam eder.
4. **Ölü kod:** `nv3_haib_read_f32_state` / `nv3_haib_write_f32_state` hiç çağrılmıyor.
5. §6.5'in kalan maddeleri değişmedi: `read_file_whole` sessiz OOM, `nv3_soa_load` 1 MiB
   tavanı, `STREAM_CHUNK` ↔ tavan %2 payı.
6. §7.4'ün "1 MiB shard, 32084 dilim → 1346,8 MB" satırı artık bu düzeltmeyle yeniden
   ölçülmeli (koşu ~812 s, bu turda tekrarlanmadı).

### 8.7 Tekrar üretim

```bash
export PATH=/tmp/zigbin:$PATH
zig build

# Dil probu: 3/7/17 alanlı struct döngüde + iki kontrol (200.000 tur)
lir build -O2 ai/noema_v3/perf/struct_literal_leak.lir --backend=native -o /tmp/vw/sl
for m in 1 2 3 4 5; do /tmp/vw/sl $m 200000; done     # ayrı süreçte tepe RSS ölç

# Struct'ı fonksiyona geçiren şekil (200.000 tur): önce 24,55 MB -> sonra 10,16 MB
lir build -O2 ai/noema_v3/perf/struct_pass_leak.lir --backend=native -o /tmp/vw/psp
/tmp/vw/psp                                            # PS_ACC=114400000.0 (önce = sonra)

# Aklanan şüphelilerin negatif kontrolleri — hepsi düz kalmalı
for f in probe_cond_free probe_tail_free probe_nested_lifetimes probe_five_mixed_allocs; do
    lir build -O2 ai/noema_v3/perf/$f.lir --backend=native -o /tmp/vw/$f
done
/tmp/vw/probe_cond_free 1 400 645          # koşullu bloktaki @free düşmüyor
/tmp/vw/probe_tail_free 1 200000 84        # inline edilmeyen fonksiyonda kuyruk @free var
/tmp/vw/probe_nested_lifetimes 1 400 645   # gerçek boyutlarla iç içe yaşam ömrü
/tmp/vw/probe_five_mixed_allocs 5 200000   # swiglu_backward'ın 5 karışık tahsisi

# Aşama probu: mod 11/14/12 izole çekirdekler, 7/9/10 aşamalar, 1/2/3 tam yol
lir build -O2 ai/noema_v3/perf/mem_bisect.lir --backend=native -o /tmp/vw/mb
/tmp/vw/mb 11 200000 645      # önce 111,37 MB -> sonra 10,09 MB
/tmp/vw/mb 2  400    645      # önce 274,46 MB -> sonra 10,13 MB
/tmp/vw/mb 3  100    645      # önce  72,28 MB -> sonra 10,09 MB

# Üretim yolu A/B: geçişi kapat (kor/opt.zig'deki çağırı), yeniden derle, ölç
lir build -O2 ai/noema_v3/perf/soa_deep_step.lir --backend=native -o /tmp/vw/sds
/tmp/vw/sds ai/noema_v3/corpus_locked/train_soa 64   # 47,73 MB -> 9,99 MB

# Kalite kapıları
lir build -O2 ai/noema_v3/perf/soa_deep_step.lir --backend=native -o /tmp/vw/sds
/tmp/vw/sds                                          # SOA_BPB=7.987905
lir build -O2 ai/noema_v3_train_cli.lir --backend=native -o /tmp/vw/train_cli
/tmp/vw/train_cli /tmp/vw/nv3_gate.npg3 20 8         # q_gate_pass=1
zig build test
python3 ai/run_tests.py                              # 222 / 0
```

---

## 9. 96 MB tek-koşu pretraining (2026-11-26)

Bölüm 6'daki 600 MB corpus **tek parçada** OOM-kill oluyordu (`read_file_whole` tüm
corpus'u RAM'e okur; peak VmHWM 3066 MB → `exit=-9`) ve `--parts 8` ile parçalı
koşmak gerekiyordu. Doğal soru: **96 MB tek-koşu zarfının içinde mi?** Ölçülü cevap:
**evet, kayıpsız.** Bu bölüm tek bir 96 MB corpus'un **tek koşuda** (parçalama yok)
kayıpsız ingest edilip production deep-pass bütçesiyle eğitilmesini belgeler. Koşu,
`440a8f2` ağacında (depth-generic EK-HNB create/forward/backward + guard `n_levels>=3`)
yapıldı; trainer varsayılan `n_levels=3`'ü kullanır ve generic router-scalar init n=3'te
eski literallerle **bit-exact** olduğundan deep-pass davranışı değişmez — bu koşu o
commit'in üretim trainer'ında 96 MB üzerinde temiz çalıştığının aynı zamanda gerçek
bir doğrulamasıdır.

### 9.1 Veri: 96 MB corpus (dürüst tanım)

`build_pretrain_corpus_at_scale.py`, sabitlenmiş havuz
(`pretrain_pool_snapshot.txt`, **2034 benzersiz cümle / 180.369 B**) ile deterministik
üretildi. Çıktı **doc düzeyinde benzersiz, cümle düzeyinde tamamen tekrarlı** (Bölüm 6.1
ile aynı yöntem): atom/n-gram istatistikleri **havuzla** sınırlı kalır, ingest/streaming/
shard/bellek davranışı **bayt miktarıyla** ölçeklenir.

| özellik | değer |
|---|---|
| havuz | 2034 benzersiz cümle, 180.369 B (sabit snapshot) |
| hedef | 96.000.000 B (96,0 MB) = havuzun **532 katı** |
| üretilen | **96.000.691 B, 163.465 doc**, tekrar eden doc **0**, üretim 2,2 s |
| ort. doc boyutu | 587 B |
| corpus sha256 (ilk 16) | `736c464b01e75197` |

### 9.2 Ölçülen sonuçlar (tek koşu, parçalama yok)

`./zig-out/bin/lir build -O2 ai/noema_v3_upload_trainer.lir --backend=native -o /tmp/ut96`
ile derlenen production trainer, 6 satırlık stdin protokolüyle (in_txt `-` out_npg3
out_nv3g `-` out_soa; line 7/8 yok → **varsayılan corpus-orantılı ama kırpılmış** deep
bütçesi) koşuldu. Peak RSS `/proc VmHWM` (100 ms polling, high-water-mark) ile ölçüldü.

| gösterge | değer | not |
|---|---|---|
| **wall** | **167,1 s** | tek koşu, ingest+graf+NPG+deep+checkpoint |
| **peak RSS (VmHWM)** | **626,0 MB** | **6,5× corpus** (75 MB part01: 489 MB = 6,5×; 600 MB tek: 3066 MB = 5,1× OOM) |
| exit / ok | **0 / 1** | fail-closed reload + anti-verbatim audit geçti |
| corpus_bytes | **96.000.691** | **tam** — kırpma yok (eski 4 MiB cap kalktı) |
| soa_docs / topics | **163.465 / 163.465** | **sıfır doc kaybı** (corpus doc = topics = soa_docs) |
| ingest_loss / ingest_flags | **0 / 24** | kayıpsız ingest |
| SoA shard | **92 shard, 581.288.077 B (581 MB)** | disk-resident, 1 MiB chunk |
| checkpoint `.npg3` | 70.712 B | reload edildi (ok=1) |
| generative graph `.nv3g` | 60.577.394 B (60,6 MB) | NV3G1 Kneser-Ney anti-verbatim graf |

**Graf/NPG modeli (havuzla sınırlı, baytla DEĞİL):**

| alan | değer | 600 MB koşusu (Bölüm 6) |
|---|---|---|
| atoms | **7419** | 7318 (aynı havuz ailesi — byte'dan bağımsız) |
| bigrams | 173.609 | — |
| trigrams | 730.664 | — |
| forbidden_4grams | 1.473.688 | — |
| forbidden_sentences | 222.518 | — |
| npg_steps | 6272 | — |
| anti_verbatim_audit_ok | **1** | 1 |

**Deep pass (ağırlık eğitimi — production bütçesi, dürüst sınır):**

| alan | değer | yorum |
|---|---|---|
| deep_budget / deep_bytes | **196.608 (192 KiB)** | corpus/16 = 6 MB **192 KiB'e kırpılmış** (Bölüm 6.4 tavanı) |
| deep_chunk_rows / deep_logits_bytes | 32 / **65.536 (64 KiB)** | **dilimli logits** (Bölüm 7 düzeltmesi) — full-t_len 2,1 GB DEĞİL |
| deep_optimizer_steps / deep_slices | 6144 / 6144 | bütçe içinde tam adım |
| deep_clipped_steps | 6144 | hepsi global L2 grad-clip (max_norm=2.0), clip_scale 0,016051 |
| deep_skipped_nonfinite_steps | **0** | NaN/Inf yok |
| deep_bpb_first → **deep_bpb_last** | 5,96118 → **4,278277** | **gerçek öğrenme: −%28,2 bits-per-byte** |
| deep_grad_norm_sq | 15.525,9 | — |
| **deep_rows_untrained** | **830.266** | dürüst: ingest edilmiş ama deep-eğitilmemiş satır |
| deep_deadline_ms / deep_deadline_stop | 420.000 / **0** | deadline'a **takılmadı** (167 s « 420 s) |

### 9.3 Yorum: ne ölçeklendi, ne sınırlandı

1. **96 MB tek koşuda OOM yok.** Peak 626 MB (6,5× corpus), 75 MB part01 veri
   noktasıyla birebir uyumlu; 600 MB'ın tek-koşu OOM eşiği (~5× mevcut RAM) çok yukarıda.
   Graf modeli corpus metnini + sözlüğü + kenar listelerini RAM'de tuttuğu için **RAM
   ~corpus boyutuyla lineer** (Bölüm 4.2) — 96 MB bu lineer zarfın rahat içinde.
2. **İngest kayıpsız ölçeklendi.** `corpus_bytes` tam (96.000.691), `soa_docs == topics
   == 163.465`, `ingest_loss=0`. Sessiz kırpma/fallback yok; 92 SoA shard'ı (581 MB)
   diskte, `shard_meta.json` sha256-committed (version 3).
3. **Graf istatistikleri havuzla sınırlı kaldı** (`atoms=7419` ≈ 600 MB'ın 7318'i):
   beklenen davranış — cümle düzeyinde tekrarlı corpus'ta n-gram çeşitliliği baytla değil
   havuzla ölçeklenir. `anti_verbatim_audit_ok=1`.
4. **Asıl sınır hâlâ derin eğitim (Bölüm 6.4 değişmedi).** Deep bütçe 192 KiB'e kırpılmış;
   96 MB'ın yalnız bu dilimi derin eğitildi, **830.266 satır untrained** (dürüstçe raporlandı,
   "eğitildi" diye ima edilmedi). Ama bütçe içinde **gerçek öğrenme** var: bpb 5,96 → 4,28
   (−%28,2), 6144 optimizer adımı, hepsi grad-clipped, 0 non-finite.
5. **Dilimli logits production'da doğrulandı.** `deep_chunk_rows=32 → deep_logits_bytes=65536`
   (64 KiB); full-t_len tahsisi (1 MiB shard için ~2,1 GB) **değil**. Bağımsız prob
   `soa_deep_step.lir` chunk_rows **verilmeden** koşulduğunda tam da bu full-t_len logits'i
   ister ve **OOM-kill olur (ölçüldü: `exit=137`)**; `chunk_rows=32` ile OOM olmaz ama 1 MiB
   shard'da 4 adım **>120 s** sürer — deep-adım maliyet tavanını (Bölüm 6.4) bağımsız olarak
   doğrular.
6. **Production zaman zarfı içinde.** `deep_deadline_stop=0`, toplam wall 167 s « 420 s deep
   deadline ve server'ın 600 s `TRAIN_TIMEOUT_MS`'i. Kırpılmış bütçe timeout'a takılmadan biter.

**Özet:** 96 MB, 600 MB'ın aksine **tek koşuda kayıpsız** işlenir (626 MB peak, 167 s);
ingest ve graf deposu baytla ölçeklenir, graf *çeşitliliği* havuzla sınırlıdır, derin
ağırlık eğitimi ise 192 KiB production bütçesiyle sınırlı kalır (830.266 satır untrained)
— ama o bütçe içinde ölçülü, gerçek bir öğrenme (bpb −%28,2) gerçekleşir.

### 9.4 Tekrar üretim

```
# 1. corpus (deterministik; sabit havuz, tek parça — 96 MB tek koşuda OOM olmaz)
python3 ai/noema_v3/build_pretrain_corpus_at_scale.py \
    --pool-file ai/noema_v3/pretrain_pool_snapshot.txt \
    --out /tmp/p96/corpus.tr.txt --target-bytes 96000000
#   → doc=163465 byte=96000691 tekrar=0 sha256=736c464b01e75197

# 2. production trainer (native -O2)
./zig-out/bin/lir build -O2 ai/noema_v3_upload_trainer.lir --backend=native -o /tmp/ut96

# 3. pretraining (stdin 6 satır: in_txt bridge out_npg3 out_nv3g progress out_soa)
#    out_soa'nın ÜST dizini (/tmp/p96) önceden var olmalı (Bölüm 6.5 #10)
mkdir -p /tmp/p96
printf '%s\n' /tmp/p96/corpus.tr.txt - /tmp/p96/out.npg3 /tmp/p96/out.nv3g - /tmp/p96/soa \
  | /tmp/ut96            # → NOEMA_TRAIN_V3 ok=1; peak RSS /proc VmHWM ile ayrı süreçte ölç
#   beklenen: ok=1 soa_docs=163465 topics=163465 corpus_bytes=96000691 ingest_loss=0
#             atoms=7419 deep_budget=196608 deep_bpb_last≈4.278 deep_rows_untrained=830266
#             deep_deadline_stop=0  ·  wall≈167 s  ·  peak VmHWM≈626 MB

# 4. (opsiyonel) deep-adım maliyeti — DİKKAT: chunk_rows verilmezse full-t_len logits
#    (~2,1 GB) ister ve OOM-kill olur; 1 MiB shard'da dilimli bile yavaştır (>120 s / 4 adım)
./zig-out/bin/lir build -O2 ai/noema_v3/perf/soa_deep_step.lir --backend=native -o /tmp/sds96
/tmp/sds96 /tmp/p96/soa/shard_0 4 32      # steps=4 chunk_rows=32 → 64 KiB logits (OOM yok)
```

---

## 10. Derin eğitim hataları ve düzeltmeleri (2026-11-26)

Bölüm 9'daki 96 MB koşusunun transkripti ve `ai/noema_v3_upload_trainer.lir`'in derin
eğitim yolu incelenirken **beş hata/sorun** bulundu ve düzeltildi. Hepsi yalnız
`upload_trainer.lir` içinde — çekirdek `noema_v3_trainer.lir` / `noema_v3_ek_hnb.lir`
değişmedi, dolayısıyla 228-test suite'i, locked checkpoint ve bit-exact referanslar
etkilenmez (`upload_trainer.lir`'i hiçbir `ai/tests/*.lir` import etmez; suite testi
`noema_v3_13_prod_non_verbatim` committed checkpoint kullanır, taze eğitim yapmaz).

### 10.1 Bulunan hatalar/sorunlar (kod kanıtlı)

| # | sorun | kök neden | düzeltme öncesi etki (96 MB) |
|---|---|---|---|
| 1 | **`deep_rows_untrained` yanlış sayıyordu** (dürüstlük hatası) | deep loop yalnız `if rows_left > 0` bloğunda `+= deep_stats[12]` (shard'ın `t_all - row_budget`'ı) biriktiriyordu; bütçe bitince **hiç açılmayan shard'lar sayılmıyordu**. `nv3_stream_pack_shards`'ın döndürdüğü toplam satır (`bytes_box[0]`) **okunmadan `@free` ediliyordu** | `deep_rows_untrained=830266` raporlandı; gerçekte **~93,25M satır** (91 dokunulmamış shard) eğitilmemişti — boşluk ~112× eksik raporlandı |
| 2 | **Window-sample coverage hatası** | `w_off = (st * 97) % (main_len - win_len - 1)` yalnız `target_steps*97 > corpus` ise sarar (küçük corpus); 96 MB'da `st*97` (st<128) ≤ 12319 → modulo identity | 128 pencerenin **hepsi ilk ~12,8 KB'da**; "graph text'in in-RAM örneği" corpus'un %99,99'unu hiç görmedi |
| 3 | **Bütçe tavanı bayattı** (az-eğitim) | 192 KiB tavanı, **Bölüm 8 `freeProvenLocalStructs` düzeltmesinden ÖNCE** ölçülen 2,10 ms/satır'a kalibreydi (192 KiB ≈ 400 s). Bölüm 8 geri-yoldaki ~1,08 KB/satır tutulmasını kaldırdı ve deep pass'i **~4× hızlandırdı** | yeniden ölçüldü: **0,534 ms/satır** (96 MB, resident graf). 192 KiB artık yalnız **~105 s** harcıyor, 420 s deadline'ın **315 s'i boşa** gidiyordu |
| 4 | **Bütçe tek shard'da harcanıyordu** (coverage) | loop `max_rows = rows_left` (tüm kalan bütçe) veriyordu → shard_0 tüm bütçeyi alıyor, shard 1..91 **hiç açılmıyordu** | `deep_shards=1`; tüm eğitim shard_0'ın head'inde, corpus çeşitliliği yok |
| 5 | **Warm-start sonucu atılıyordu** (sessiz-başarısızlık telemetry boşluğu) | `let _warm = nv3_trainer_load_npg(...)` dönüşü kullanılmıyordu | promoted checkpoint eksik/bozuk olsa model **sessizce** seed-42 init'e düşer, transkriptte tek kelime yok |

### 10.2 Düzeltmeler

1. **`deep_rows_untrained` artık dürüst:** `bytes_box[0]` (tüm shard'lara paketlenen toplam
   payload = toplam eğitilebilir satır) ingest sırasında `soa_total_rows`'a yakalanıyor ve
   `deep_rows_untrained = soa_total_rows - deep_bytes` olarak raporlanıyor (tüm shard'lar
   üzerinden, yalnız dokunulanlar değil). Yeni anahtar `deep_total_rows` paydayı veriyor.
2. **Window örnekleri tüm corpus'a eşit yayılıyor:** `w_off = (st * (main_len - win_len - 1))
   / target_steps` — her corpus boyutunda `[0, span)` üzerinde düzgün, deterministik.
3. **Bütçe tavanı 192 KiB → 768 KiB** (yeniden kalibre): 0,534 ms/satır × 768 KiB ≈ 420 s,
   yani `NV3_UT_DEEP_DEADLINE_MS` deadline'ı tasarlandığı gibi kullanılıyor.
4. **Bütçe shard'lara yayılıyor:** `per_shard = deep_budget / shard_count` (taban `deep_chunk`),
   loop'ta `rows_left` buna cap'leniyor. İki kazanç: (a) deep pass artık **her shard'ın
   head'ini** örnekliyor (tüm corpus), (b) **per-shard deadline guard etkili** — artık ~4,5 s'lik
   kısa çağrılar arasında ateşleniyor (bütçenin tamamını koşan tek bir shard'dan sonra değil),
   böylece yükseltilmiş 768 KiB tavanı per-satır maliyeti host yükü/corpus boyutuyla kaysa bile
   deep pass'i ~420 s'de robust şekilde sınırlıyor.
5. **`warm_start_ok` raporlanıyor:** load sonucu artık yakalanıp transkripte yazılıyor.

### 10.3 Ölçülen sonuçlar (96 MB corpus, önce / sonra)

İkisi de tek koşu, native -O2, varsayılan bütçe yolu (stdin line 7 yok). "Önce" = Bölüm 9
(eski 192 KiB tavan, yayma yok); "Sonra" = düzeltilmiş binary.

| gösterge | önce (Bölüm 9) | **sonra (düzeltilmiş)** |
|---|---|---|
| deep_shards | 1 | **92** (tüm shard'lar) |
| deep_bytes (eğitilen satır) | 196.608 | **786.416** (4×) |
| deep_optimizer_steps | 6.144 | **24.656** |
| **deep_bpb_first → last** | 5,96118 → 4,278277 | 5,96118 → **2,209998** |
| deep_rows_untrained | 830.266 **(eksik sayım)** | **93.252.615 (dürüst)** |
| deep_total_rows | (raporlanmıyordu) | **94.039.031** |
| warm_start_ok | (raporlanmıyordu) | **1** |
| deep_deadline_stop / deep_bad_shards | 0 / 0 | **0 / 0** |
| deep_skipped_nonfinite_steps | 0 | 0 |
| ok / anti_verbatim_audit_ok | 1 / 1 | **1 / 1** |
| ingest_loss / soa_docs / corpus_bytes | 0 / 163.465 / 96.000.691 | **0 / 163.465 / 96.000.691** (kayıpsız, değişmedi) |
| wall / peak RSS (VmHWM) | 167,1 s / 626 MB | **526,0 s / 626 MB** (< 600 s timeout) |

**Ana bulgu — yayma öğrenmeyi ölçülebilir şekilde iyileştiriyor.** Aynı 768 KiB bütçede:
shard_0'ın head'ine harcanınca `bpb_last=3,242` (Bölüm 9-ölçüm koşusu), 92 shard'a yayılınca
**`bpb_last=2,210`**. Eşit satır sayısı, daha çeşitli coverage → belirgin daha düşük bpb.
`deep_bad_shards=0`: 92 shard'ın hepsi yüklendi (Bölüm 6.5 #11 doc-taşması kırılganlığı
tetiklenmedi; corpus ~587 B/doc, taşma « 21 KB pay).

**Zaman zarfı:** deep pass ~414 s (768 KiB / 0,534 ms/satır), `deep_deadline_stop=0` (bütçe
420 s deadline'ın hemen altında bağladı); overhead (ingest+graf+NPG+window+checkpoint+probe)
~112 s; toplam **526 s < 600 s** server `TRAIN_TIMEOUT_MS`. Maliyet host yüküyle yükselirse
deadline guard (yayma sayesinde ~4,5 s'de bir ateşlenir) deep pass'i 420 s'de keser → toplam
≤ ~532 s kalır. Yani tavan yükseltmesi timeout güvenliği pahasına değil.

### 10.4 Production yolu bozulmadı (phase10-proxy)

`phase10_prod_audit.py` trainer'ı **5 satır stdin** ile (out_soa YOK) çağırır → shard pack ve
deep pass atlanır (yukarıdaki düzeltmeler 1-4 bu yolda no-op), yalnız window-sample loop koşar
(düzeltme 2 burada aktif). Prod corpus (`corpus_prod_foundation.tr.txt`, 19.620 B) ile proxy koşu:

```
ok=1  anti_verbatim_audit_ok=1  topics=48  corpus_bytes=19620  warm_start_ok=1
soa_shard_count=0  deep_shards=0  deep_rows_untrained=0  window_len=48 window_steps=16 window_bytes=768
artifacts: out.npg3=70712 B  out.nv3g=211321 B  (ikisi de non-empty)
```

phase10'un trainer assert'lerinin hepsi (`ok==1`, `anti_verbatim_audit_ok==1`,
`topics >= len(upload_lines)`, non-empty `.npg3`/`.nv3g`) geçiyor. Anti-verbatim garantisi
graf-taraflı (`.nv3g` forbidden listeleri ingest'ten, değişmedi), dolayısıyla window-sample
ağırlık değişikliği onu etkilemez; `anti_verbatim_audit_ok=1` bunu doğruluyor.

### 10.5 Tekrar üretim

```
# corpus (Bölüm 9.4 ile aynı, deterministik 96 MB)
python3 ai/noema_v3/build_pretrain_corpus_at_scale.py \
    --pool-file ai/noema_v3/pretrain_pool_snapshot.txt \
    --out /tmp/p96/corpus.tr.txt --target-bytes 96000000

# trainer (düzeltilmiş kaynak) + 96 MB koşusu (varsayılan bütçe = 768 KiB + yayma)
./zig-out/bin/lir build -O2 ai/noema_v3_upload_trainer.lir --backend=native -o /tmp/ut96c
mkdir -p /tmp/p96v
printf '%s\n' /tmp/p96/corpus.tr.txt - /tmp/p96v/out.npg3 /tmp/p96v/out.nv3g - /tmp/p96v/soa \
  | /tmp/ut96c        # peak RSS /proc VmHWM ile ayrı süreçte ölçülür
#   beklenen: ok=1 anti_verbatim_audit_ok=1 warm_start_ok=1 deep_shards=92 soa_shard_count=92
#             deep_bytes≈786416 deep_total_rows=94039031 deep_rows_untrained≈93252615
#             deep_bpb_last≈2.21 deep_deadline_stop=0 deep_bad_shards=0 · wall≈526 s · peak≈626 MB

# phase10-proxy (küçük prod corpus, 5 satır stdin, out_soa yok → deep pass no-op)
printf '%s\n' ai/noema_v3/corpus_prod_foundation.tr.txt - /tmp/p10.npg3 /tmp/p10.nv3g - \
  | /tmp/ut96c        # beklenen: ok=1 anti_verbatim_audit_ok=1 topics=48 warm_start_ok=1

# per-satır maliyeti ölçümü (Bölüm 9-sonrası yeniden kalibrasyon; line 7 = açık bütçe, deadline off)
#   192 KiB → 167,1 s ; 768 KiB → 482,0 s  ⇒  marginal (482-167)/(786432-196608) = 0,534 ms/satır
```


---

## Bölüm 11 — Pretraining hız + kalite optimizasyonu (ölçüm-güdümlü)

### 11.1 Görev ve yöntem

Amaç: noema_v3 derin pretraining'in **hem hızını (wall) hem kalitesini (bpb)** birlikte artırmak;
«ölçmeden iddia yok» ilkesiyle. Hızlı iterate için 8 MB A/B çatısı kuruldu (`/tmp/ab/ab.py`:
`corpus8.tr.txt`, stdin satır 7=bütçe, satır 8=`chunk_rows`; `bpb_last`/`wall`/`steps`/tepe RSS).
Taban (üretim: düz lr=0.015, ns_steps=4, max_grad_norm=2.0, chunk_rows=32, bütçe=128 KiB):
**wall=55.0 s, bpb_last=3.181, steps=4096, clipped=4096 (her adım kırpılıyor), nonfinite=0.**

### 11.2 Wall dağılımı (zaman nereye gidiyor)

İki-bütçe sondası (256 vs 4096 adım; bütçe=8192 → wall=14.0 s) + chunk süpürmesi 55 s'yi ayrıştırır:
**pack** (corpus→SOA, 8 M satır) ~11.3 s (%21); **ileri/geri** ~0.212 ms/satır → 27.8 s (%51);
**apply_grads** (Muon+Adam) ~3.90 ms/adım → 16.0 s (%29; Newton–Schulz ~%40, eleman-bazlı ~%60);
adım maliyeti (55−14)/(4096−256) = **10.68 ms/adım**. Eğitim baskın (%79).

### 11.3 8 MB A/B sonuçları — ve neden YANILTICI

| varyant (8 MB, chunk=32) | wall | bpb_last | kalite | hız |
|---|---|---|---|---|
| taban lr=0.015 | 55.0s | 3.181 | — | — |
| chunk=16 (8192 adım) | 71.1s | 2.573 | +%19 | −%29 |
| chunk=64 (2048 adım) | 61.8s | 3.019 | +%5 | −%13 |
| lr=0.030 / 0.045 / 0.060 | 55s | 3.095 / 3.003 / 2.911 | +%2.7…+%8.5 | nötr |
| ns_steps=3 | 53.4s | 3.302 | −%3.8 | +%2.9 |
| shard-başına kosinüs (peak 0.030→min 0.003) | 55.6s | 3.156 | +%0.8 | nötr |

8 MB'da lr=0.060 «+%8.5 Pareto kazancı» gibi GÖRÜNDÜ. Bu **yanıltıcıydı** (bkz. 11.4).

### 11.4 🔴 8 MB lr yanıltıcı — 96 MB production U-şekilli (lr=0.015 optimal)

lr=0.060, 96 MB production'da (varsayılan bütçe=786432, **24656 adım**) doğrulandı:

| production lr (96 MB) | deep_bpb_last | tabana göre |
|---|---|---|
| 0.010 | 2.797371 | +%26 KÖTÜ |
| **0.015 (taban)** | **2.209998** | **optimal (dip)** |
| 0.060 | 2.817807 | +%27 KÖTÜ |

**U-şekilli:** production'da lr=0.015 OPTİMAL; hem yüksek (0.060, over-shoot) hem düşük (0.010, yavaş
yakınsama) lr kaliteyi ~%27 düşürür. 8 MB'ın «lr=0.060 +%8.5» sonucu production'da **TERSİNE** döndü
(−%27). Sebep: 8 MB step rejimi (4096 adım) production'ı (24656 adım) temsil etmiyor — az-adımda
yüksek lr hızlı yakınsar (iyi), çok-adımda over-shoot eder (kötü). **lr optimali adım sayısına bağlı.**
lr=0.060 REDDEDİLDİ (kod tabana geri alındı, regresyon önlendi).

### 11.5 ✅ KAZANÇ: per-shard warmup+cosine LR çizelgesi (96 MB production doğrulandı)

Düz lr=0.015 yerine **shard-başına warmup+kosinüs** çizelge: `lr_shard = nv3_preopt_lr(di+1,
warmup_shards, shard_count, 0.020, 0.010)` — peak 0.020 → min 0.010, %10 warmup (`warmup_shards =
shard_count/10`). Ortalama lr ≈ 0.015 (= U-şekilli production optimumu, 11.4), şekil üzerine warmup
-stabilitesi + sonda decay (generalization) ekler. `run_soa_chunked`'a yalnız `lr_shard` geçirilir →
kernel ve özellik testleri (noema_v3_03/05) değişmez (per-shard, `upload_trainer.lir` deep pass).

96 MB production verify (varsayılan bütçe=786432, 92 shard, 24656 adım):

| config | deep_bpb_last | wall | nonfinite | descent | locked shard |
|---|---|---|---|---|---|
| düz lr=0.015 (taban, §10.5) | 2.209998 | 526.0s | 0 | ✓ | bit-exact |
| **schedule (peak 0.020→min 0.010)** | **2.098708** | **530.6s** | **0** | **✓** | **bit-exact** |

**Kalite +%5.0 (bpb_last 2.210→2.099), hız nötr (526→530.6 s, +%0.9), bütçe/kapsam korundu,**
`deep_shards=92`, `ingest_loss=0`, `anti_verbatim_audit_ok=1`, `warm_start_ok=1`, `deep_deadline_stop=0`.
Çizelgenin son shard'ı min-lr=0.010'da koşar (son-dilim `bpb_last`'i kötümser gösteren bir önyargı) —
buna RAĞMEN bpb_last tabandan iyi, yani kazanç gerçek (generalization), önyargı direction'ı doğrultuda.

Ayrıca **`deep_bpb_merged` telemetrisi eklendi** (`deep_stats[9]`, `print`): schedule koşusu
`deep_bpb_merged=3.178866` verdi (son shard'ın tüm-dilim ortalaması; erken dilimler model henüz
eğitilirken skorlandığı için `bpb_last` 2.099'dan yüksek — beklenen, düşüş yönü tutarlı). Taban
binary'de bu telemetri yoktu, bu yüzden birincil karşılaştırma `bpb_last` (2.210 vs 2.099) üzerinden.

### 11.6 Ders: A/B harness production step/bütçe rejimini eşleştirmeli

Hızlı 8 MB A/B, adım-sayısına-bağımlı hiperparametreler (lr, çizelge, chunk) için **YANILTICI**:
8 MB'da lr=0.060 «+%8.5» ve çizelge «artefakt» göründü; 96 MB production'da lr=0.060 **−%27 (RED)**
ve çizelge **+%5 (KAZANÇ)** — tam tersi. Ders: hız/kalite iddiaları production-reprezentatif rejimde
(96 MB veya eşleşen adım/bütçe) doğrulanmalı. «Ölçmeden iddia yok» burada iki kez işledi: 8 MB
iddiası 96 MB'da çürütüldü (lr), sonra 96 MB'da gerçek kazanç bulundu (schedule).

### 11.7 Reddedilen alternatifler (ölçüldü)

lr=0.060 (96 MB −%27 kalite); ns_steps 4→3 (8 MB −%3.8 kalite, +%2.9 hız → net olumsuz); chunk=16
(8 MB +%19 kalite ama −%29 hız; production 49152 adım → step rejimi farklı, hız felaketi); bütçe
küçültme (8 MB wall +%42 bütçe −%51, ama kapsam/§10-düzeltme tradeoff + `bpb_last` son-shard
gürültüsü: 2000→2.729, 3128→3.204, 4096→2.911 tekdüze değil) → bütçe=786432 korundu.

### 11.8 Regresyon paketi + tekrar üretim

Regresyon paketi (`python3 ai/run_tests.py`): **228 geçti / 0 başarısız** — schedule + `deep_bpb_merged`
telemetrisiyle; `noema_v3_03`/`05` özellik testleri (NS ortogonallik max_err<0.001, bpb-descent,
fail-closed) ve `train_cli` q_gate dahil hepsi yeşil. Kod değişikliği yalnız `upload_trainer.lir`
deep-pass'inde (per-shard `lr_shard` çizelgesi + `deep_bpb_merged` atama/print); `run_soa_chunked`,
`noema_v3_preopt`, `noema_v3_trainer` kernel'leri ve testler değişmedi (per-shard tasarım gereği).
Kilitli shard `SOA_BPB=7.987905` bit-exact korundu (deep pass onu eğitmiyor); `arch_hash` değişmedi.

```
# schedule (peak 0.020 -> min 0.010, %10 warmup) + bpb_merged telemetrisi, 96 MB production verify
./zig-out/bin/lir build -O2 ai/noema_v3_upload_trainer.lir --backend=native -o /tmp/ab_sched
mkdir -p /tmp/p96v_sched
printf '%s\n' /tmp/p96/corpus.tr.txt - /tmp/p96v_sched/out.npg3 /tmp/p96v_sched/out.nv3g - /tmp/p96v_sched/soa \
  | /tmp/ab_sched        # 6 satır stdin -> varsayilan butce (786432) + per-shard schedule
#   beklenen: deep_bpb_last≈2.099 (taban 2.210, +%5 kalite) · deep_bpb_merged≈3.18 · wall≈530s
#             ok=1 warm_start_ok=1 deep_shards=92 deep_skipped_nonfinite_steps=0 ingest_loss=0
#             anti_verbatim_audit_ok=1 · locked shard SOA_BPB=7.987905 bit-exact · descent ✓
```

---

## Bölüm 12 — Model derinliği sistemi + kırpma (clipping) düzeltmeleri

### 12.1 Görev

(a) Model derinliği sistemini iyileştir, (b) model eğitimindeki kırpma sorunlarını düzelt.
İkisi de ölçümle doğrulandı: derinlik bug'ı yeni test 16 ile (pre-fix FAIL → post-fix PASS),
kırpma düzeltmesi 96 MB production A/B ile.

### 12.2 🔴 Derinlik bug'ı: optimizer depth-3 sabit-kodluydu

`nv3_ek_hnb_create/forward/backward` herhangi bir `n_levels >= 3` için genelleşmişti (layout
`18+4n` slice, `nv3_sl_*` yardımcılar, fail-closed create guard, depth 4/5'te sonlu-fark
doğrulaması). Ama **`nv3_trainer_apply_grads_tele` 30-slice'lık depth-3 layoutuna sabit-kodluydu**
(`NV3_SL_L0..L2` tripletleri, `ROUTER_SC` genişliği 12, yalnız `U1/U2`, `REV_* = 17..20`).
Sonuçlar (n_levels > 3'te):
- Level >= 3 WK/WV/WQ matrisleri **hiç güncellenmiyordu** (sessizce donmuş derin seviyeler).
- Router scalars `5n-3` yerine 12 genişlikle güncelleniyordu (n=4'te 17'nin 12'si).
- `NV3_SL_REV_WK = 17`, n=4'te router-scalar slice'ına denk gelip **d x dk matris adımıyla
  17-genişliğindeki slotun ötesine yazıyordu** (komşu slice'lara heap taşması).
- n=5'te slice 30..37 (SwiGLU + head) **hiç ziyaret edilmiyordu**.
- Üreteç yolunda aynı sınıf bug: `tr.offs[NV3_SL_HEAD_W]` (28) — n>3'te yanlış slice.
Yani "derinlik sistemi" yarımdı: fwd/bwd her derinliği desteklerken optimizer yalnız depth-3'te
doğruydu; deeper modeller sessiz bozulma + bellek taşması üretirdi.

### 12.3 Düzeltme: depth-generic optimizer yürüyüşü

`apply_grads_tele` artık `tr.n_levels` + `nv3_sl_*` yardımcılarla yürüyor: sabit prefix (0..4)
aynı, level tripletleri `k = 0..n-1` döngüsü, router scalars `nv3_router_scalars(n)` genişlikle,
u-vektörleri `j = 1..n-1` döngüsü, REV/RMS1/SW/HEAD `n`-türetili indekslerle. Üreteçteki head_w
okuması `nv3_sl_head_w(tr.n_levels)` oldu. `nv3_apply_mat/diag_slice` offs okumaları native-safe
`@ptr_add + [0]` şekline geçti (depth-türetili loop indeksleri için; bkz. `nv3_sl_p` notu —
`arr[const + non_pow2*loop_var]` miscompile şekli). Fail-closed guard: `n_levels < 3` optimizer'da
da panic (create guard'ının aynası). Slice güncellemeleri bağımsız (ayrık w/m/v bölgeleri) ve her
slice n=3'te birebir aynı `(w, g, m, v, lr, wd, cscale, prev_step)` adımını alıyor → **default
derinlikte sayılar bit-exact**: locked shard `SOA_BPB=7.987905` her iki modda (legacy + single-slice)
korundu, suite yeşil.

### 12.4 Kanıt: test 16 (depth-generic optimizer pin) + çürütme

`ai/tests/noema_v3_16_depth_generic_opt.lir` (3 kontrol): (1) n=3'te yardımcılar `NV3_SL_*`
sabitlerini birebir üretiyor (30 slice, 12 router scalar); (2) n=4'te level-3 WK/WV **son
elemanlarına kadar** güncelleniyor (Muon matris adımı) ve zero-grad wd=0 kanaryalar (router
scalars, head bias) **bit-exact değişmiyor** — pre-fix'te bu kanaryalar REV_WK matris adımının
çöpüyle mutasyona uğruyordu; (3) n=5'te 38 slice'ın **hepsi** eğitiliyor (slice-başına en az bir
parametre hareket ediyor). **Çürütme ölçüldü:** test, pre-fix trainer'a karşı (git HEAD sürümü)
`check2 pass=0, check3 pass=0 → SOME_FAIL`; düzeltilmiş trainer'la `ALL_PASS` (native/vm/c üçünde).

### 12.5 🔴 Kırpma sorunu: %100 clip = kalıcı rescaler, outlier koruması değil

96 MB production telemetrisi (deep_grad_norm_sq/clip_scale + yeni gnorm-max izleme): tipik gradyan
normu **70-95**, tüm-run maksimumu **1811** (`deep_gnorm_sq_max=3280662`, 24388 adım) — ama
`max_grad_norm = 2.0`. Sonuç: **her adım kırpıldı** (`deep_clipped_steps == deep_optimizer_steps`,
24656/24656), `clip_scale ≈ 2/gnorm ≈ 0.021-0.028` → gradyanlar her adımda ~35-45x küçültüldü.
Bu, outlier koruması değil **kalıcı, adım-adım değişen bir yeniden ölçekleme**: Adam'ın ölçek
-değişmezliğini değişken cscale ile bozar, Muon'da momentum EMA'sının karışım oranlarını çarpıtır
(NS ortogonalizasyonu ölçeği zaten sildiği için matrislerde asıl etki momentum karışımında) ve
`deep_clipped_steps` telemetrisini anlamsızlaştırır (hep %100).

### 12.6 Düzeltme: eşik 128.0 + kırpma gözlemlenebilirliği

- Deep-pass çağrısında `max_grad_norm: 2.0 → 128.0`: tipik normun (70-95) ~1.4-1.8x üstü →
  kırpma yalnız gerçek spike'larda devreye girer; 1811'lik tepe hâlâ 14x kırpılıyor (koruma duruyor).
  Quick/window yolu (2.0) ve train_cli/locked pinler değişmedi (deep-pass-dışı sayılar bit-exact).
- Gözlemlenebilirlik: `run_soa_chunked` `stats[15]` (eski reserved slot) artık **shard'ın adım-max
  pre-clip grad-norm² (x1e6)** değerini taşıyor (tele sink yoksa 0); upload_trainer shard'lar arası
  max'i `deep_gnorm_sq_max` / `deep_gnorm_max` olarak basıyor. Sayısal yol değişmedi (telemetri-only).

### 12.7 96 MB production A/B (schedule korunarak)

Kontrol (schedule, max_norm=2.0, 92/92 shard, deadline_stop=0, wall 530.6 s): `deep_bpb_last=2.098708`,
`deep_bpb_merged=3.178866`, `deep_clipped_steps=24656/24656 (%100)`, tipik son-adım gnorm 70-95.
A/B (schedule korunarak, max_norm=128.0, deadline 465 s): wall 552.3 s, **92/92 shard,
deadline_stop=0**, `deep_bpb_last=2.055131` (**-%2.1**), `deep_bpb_merged=3.180432` (+%0.05,
gürültü seviyesinde nötr), **`deep_clipped_steps=8117/24656 (%32.9)`**, `deep_gnorm_max=3529.3`,
nonfinite=0, descent 5.96118 -> 2.055, ingest_loss=0, anti_verbatim=1, peak 626 MB.

Okuma: kalite nötr-hafif iyi (güvenilir merged metriği nötr, son-slice bpb_last hafif iyi),
kırpma semantiği düzeldi (%100 kalıcı rescale -> %33 gerçek spike kırpması) ve artık gözlemlenebilir.
Dürüst not: ham gradyan rejiminde gnorm dağılımı bastırılmış rejimin (gnorm_max 1811) göründüğünden
geniş (3529'a kadar kuyruk); 128 eşiği dağılımın üst üçte birini kırpıyor. Eşik artık veriyle
tartışılabilir bir noktada (telemetri mevcut) — 2.0'daki gibi yapısal olarak anlamsız değil.

### 12.8 Yan bulgu: deadline guard bıçak sırtındaydı (420 s → 465 s)

Telemetri koşusu (wall 547.4 s, +%3 host varyansı) deadline guard'ı tetikledi: `deep_deadline_stop=1`,
**91/92 shard**, bpb_last shard-90'ın son-slice değerine (5.12) düştü — karşılaştırma geçersiz.
Sebep: 768 KiB bütçe 0.534 ms/row ile ~420 s iş ve deadline tam 420 s → tipik deep-pass süresi
(ölçülen ~405-427 s) eşiğin hemen altında/üstünde salınıyor. Düzeltme: `NV3_UT_DEEP_DEADLINE_MS
465000` — guard'ın amacı (per-row maliyet drift ederse pass'i sınırlamak) duruyor, ölçülen ±%3-8
varyans sığıyor; en kötü durum ingest (~90 s) + deep (465 s) = ~555 s < 600 s TRAIN_TIMEOUT_MS
sözleşmesi korunuyor. A/B koşusu bu düzeltmeyle 92/92 shard tamamladı (deadline_stop=0, wall 552.3 s).

### 12.9 Regresyon paketi + tekrar üretim

Suite: **231 geçti / 0 başarısız** (228 + yeni test 16 x 3 backend). Locked shard pin:
`/tmp/sds ai/noema_v3/corpus_locked/train_soa 1 0` ve `... 1 1024` → `SOA_BPB=7.987905` (bit-exact,
iki mod). Özellik testleri (NS orto, bpb descent, fail-closed) yeşil; `arch_hash` değişmedi
(n_levels zaten hash dışında, fail-closed validate total_params üzerinden).

```
./zig-out/bin/lir build -O2 ai/noema_v3_upload_trainer.lir --backend=native -o /tmp/ut96e
# 96 MB verify: python3 /tmp/p96/run96_clip.py   (binary /tmp/ut96e, OUT /tmp/p96v_clip)
# depth pin:   ./zig-out/bin/lir run ai/tests/noema_v3_16_depth_generic_opt.lir --backend=native
```

### 12.10 İkinci iterasyon: depth-4 e2e öğrenme pin'i + kırpma eşiği 256 A/B

**Test 16 check 4 — depth-4 end-to-end bpb descent:** n=4 model, locked SoA fixture'da
(645 satır) 6 eğitim adımı + run_soa üzerinden initial→final bpb düşüşü pin'i (test 05'in
depth-3 descent pin'inin derin karşılığı). Üç backend'de (native/vm/c) PASS. **Dürüst çürütme
notu:** bu kontrol pre-fix trainer'a karşı da pass verdi — bozuk layout'ta level 0-2 + head
eğitilmeye devam ettiği için "mangled hybrid" bile fixture'da bpb düşürebiliyor; keskin
pre-fix çürütücüler check 2/3 (pass=0). Check 4'ün rolü entegre depth-4 hattını
(fwd+bwd+depth-generic optimizer+descent) gelecek regresyonlara karşı kilitlemek.

**Kırpma eşiği ikinci iterasyon (128 → 256):** 128 eşiğinde clip rate %32.9'da kaldı
(8117/24656; ham-gradyan rejiminde gnorm dağılımı 3529'a kadar kuyruklu) — %100'den büyük
iyileşme ama outlier guard hâlâ sık devrede. Standart boyutlama tipik normun ~2-3x'i:
256.0 = tipik 70-95'in ~2.7-3.7x'i, gerçek spike'ları (3529) hâlâ ~14x'e kadar kırpıyor.
96 MB production A/B (schedule + deadline 465 s korunarak, kontrol = 128 koşusu):

| eşik | clip rate | deep_bpb_last | deep_bpb_merged | gnorm_max | wall | shards |
|---|---|---|---|---|---|---|
| 2.0 (§12.7 kontrol) | 24656/24656 (%100) | 2.098708 | 3.178866 | 1811 (bastırılmış rejim) | 530.6s | 92/92 |
| 128.0 (§12.7) | 8117/24656 (%32.9) | 2.055131 | 3.180432 | 3529 | 552.3s | 92/92 |
| **256.0 (bu A/B)** | 1004/24656 (%4.1) | **2.125247** | **3.169150** | 1826 | 571.4s | 92/92 |

Karar: **256.0 benimsendi.** Birincil güvenilir metrik merged bpb üç koşunun en iyisi
(3.169150; 128'e göre -%0.35, 2.0 kontrola göre -%0.31 - tek koşuda küçük ama yönü tutarlı bir
kazanç); clip rate %100 -> %33 -> **%4.1** ile kırpma artık gerçek bir outlier guard (standart
boyutlamada hedeflenen bant); spike koruması duruyor (run-max 1826, 1004 adımda kırptı, 7x'e
kadar). bpb_last bu koşuda 2.125 (128 koşusunun 2.055'inden kötü) ama son-slice metrinin
bilinen gürültüsü içinde: üç koşunun spread'i 2.055-2.125 (~±%3), merged spread'i 3.169-3.180
(±%0.2). Dürüst sonuç: kalite merged'da nötr-hafif iyi, son-slice'da gürültü; semantik düzeltme
(anlamlı clip rate + gözlemlenebilirlik) net kazanım. 92/92 shard, deadline_stop=0 (deep ~451 s
< 465 s), nonfinite=0, descent 5.96118 -> 2.125, ingest_loss=0, anti_verbatim=1, peak 626 MB.
Not: host varyansı wall'ı 530.6 -> 552.3 -> 571.4 s taşıdı; 465 s deadline'ı deep-pass'i
(~451 s) hâlâ güvenli marjla kapsıyor.

### 12.11 Gerçek inference: prompt→response harness (production şekli)

`ai/noema_v3/perf/prompt_response.lir`: eğitimli production checkpoint'i (8828 parametre,
NV3_P6 şekli d_model=12/d_k=8/d_h=20/conv_k=3 — 96 MB production koşusunun `out.npg3`'ü)
yükleyip gerçek ağırlık-güdümlü üretim yolunu (`nv3_trainer_generate_utf8_valid`, phase-9
bench'in pinlediği fonksiyon) çalıştırır; yanıt baytları + üretici metrikleri (nll nats/byte,
normalize entropi, seçilen-bayt olasılığı) basar. Not: `noema_v3_infer_cli.lir` küçük TEST
şeklini (d_model=6) sabit-kodladığı için production checkpoint'lerinde fail-closed düşer
(n_params uyuşmazlığı); bu harness production şeklinin karşılığıdır.

Clip-256 koşusunun checkpoint'iyle (bpb_first 5.96118 → bpb_last 2.125247, merged 3.169150,
24656 adım) ölçülen gerçek çıktılar (gen_len=96, prov=USER_INPUT):

| prompt | yanıt (ilk ~60 B) | nll | prob |
|---|---|---|---|
| `Türkiye'de bugün hava` | `kğğrekindeni kçrakkalını dölççrelerilde birçeklemeliğindeni...` | 1.035 | 0.436 |
| `Merhaba nasılsın?` | `yümçeklendelinde kçrakkğğreki birildeninedik dönçreseli sayrı...` | 1.086 | 0.436 |
| `Deniz kenarında bir ev` | `rilendekinde kçrakkğğreli birçekleridiriniyneliği döndeğilde...` | 1.125 | 0.415 |
| `The meaning of life is` | `aktını kçrarkalırdağlendeklerini döndeliriniylççreki birßçemeliğik...` | 1.170 | 0.391 |

Dürüst değerlendirme: (1) Model Türkçe ortografi + morfolojiyi öğrenmiş — geçerli UTF-8,
gerçek ek zincirleri (-lerilde, -meliği, -ndekinde), boşluklu kelime yapısı, Türkçe karakter
dağılımı (ğ/ç/ö/ı); nadir ß sızıntısı var. (2) Anlamsal prompt-koşulluluk YOK: yanıtlar
prompt'tan büyük ölçüde bağımsız, model kendi yüksek-olasılıklı fragman attractörüne düşüyor
("kçrakkğğre...", "yümçekleme..."); İngilizce prompt da Türkçe-benzeri yanıt üretiyor.
(3) Ölçülebilir prompt duyarlılığı mevcut: İngilizce bağlam nll'i yükseltip (1.035→1.170)
prob'u düşürüyor (0.436→0.391) — model İngilizce bağlamı "beklenmedik" buluyor. Bu, 8828
parametrelik byte-düzeyi bir modelin 768 KiB eğitim bütçesiyle (24656 adım) ulaşabileceği
dürüst seviyedir: ortografi/morfoloji gerçek, dilbilgisi-ötesi kompozisyon yok.

### 12.12 Taze koşu: uçtan uca deterministik reproduksiyon (ölçüldü)

`e7527a4` koduyla sıfırdan koşulan 96 MB production eğitimi (fresh sandbox: corpus sha256
`736c464b01e75197` bit-exact yeniden üretildi), clip-256 A/B koşusunun **tüm deep metriklerini
bit-bit reproduce etti**: bpb_first=5.96118, bpb_last=2.125247, merged=3.169150,
gnorm_max=1825.777725, clipped=1004/24656, nonfinite=0, 92/92 shard, deadline_stop=0.
Checkpoint sha256(ilk 16)=`1f53dba8c03fb10c`; wall 566.1 s (host varyansı bandı 530.6-571.4 s —
sayılar varyanstan etkilenmiyor, yalnız wall etkileniyor). Inference da deterministik: aynı
prompt kümesi `prompt_response` harness'ıyla **bit-identical yanıtlar + 6 ondalık aynı
metrikler** verdi. İki ek dürüst gözlem: (1) attractör kanıtı — `Su hayattır çünkü` ile
`Bir zamanlar uzak bir köyde` promptları **bayt-özdeş yanıt** üretti (model prompt'tan
bağımsız kendi yüksek-olasılık fragmanına yakınsıyor; §12.11'in somut doğrulaması);
(2) 192-bayt uzun üretimde ilk cümle-sonu noktası göründü (noktalama da öğrenilmiş),
nll 1.228'e yükseldi (uzayan kuyrukta kendi seçtiği baytlar dışında daha "şaşırtıcı" bölge).

---

## Bölüm 13 — Full-corpus modu: bütçe üst sınırı yok, veriseti eksiksiz

### 13.1 İstek ve tasarım kararı

İstek: "eğitim bütçesi üst sınırı olmasın; gerçek veriseti eksiksiz, yüksek kalitede
işlensin." Mevcut durum: production deep pass corpus'un yalnız %0.83'ünü eğitiyordu
(786.432 / 94.039.031 satır, `deep_rows_untrained=93.252.615`) çünkü 600 s server
kontratı (`TRAIN_TIMEOUT_MS`, apps/noema-chat/server.mjs) bütçeyi 768 KiB + 465 s
guard ile sınırlıyordu.

Tasarım: **stdin satır 7 = `-1` (veya `full`) → FULL-CORPUS modu.** Üst sınır bu modda
yok: `deep_budget = main_len` (corpus bayt sayısı, paketlenmiş satır toplamının üst
sınırı), wall-clock guard devre dışı, **her satır eğitilir → `deep_rows_untrained=0`**.
DEFAULT yol değişmedi (bounded 768 KiB / 465 s): 600 s kontratlı senkron production
akışı bozulmaz; eksiksiz eğitim explicit uzun-iş talebidir. Eğitim semantiği iki modda
aynı: per-shard warmup+cosine schedule (peak 0.020 → min 0.010), max_grad_norm=256,
fail-closed guard'lar; chunk 32 satır (adım sayısı kaliteyi belirler, §7).

### 13.2 İki düzeltme

**(a) En az bir warmup shard'ı.** `warmup_shards = shard_count / 10`, 10'dan az
shard'da 0 veriyordu → schedule peak lr'den warmup'sız başlıyordu. `if < 1 { = 1 }`:
96 MB production şekli (92 shard → 9 warmup) bit-exact değişmedi.

**(b) Bütçe bolluğunda spread atlanır — R1'in yakaladığı gerçek bug.** Deep bütçe
shard'lara `per_shard = budget / shard_count` olarak yayılır (bounded modda doğru:
tüm shard'lardan örnekler + deadline guard'ı etkili kılar). Ama bütçe TÜM satırları
kapladığında bu ortalama, eşit-olmayan shard'larda (kuyruk shard'ı küçük) büyük
shard'ları kesiyor: **R1 (8 MB full, ilk koşu) `deep_bytes=7.647.818` eğitti ama
`deep_rows_untrained=190.021` (%2.4) raporladı** — per_shard = 8.000.495/8 = 1.000.061,
shards 0..6'nın ~1.027k satırını kesti; shard_7'nin (647.391) artığı aktarılmadı.
Düzeltme: spread artık MODA değil **KITLIĞA** bağlı — yalnız `deep_budget <
soa_total_rows` iken uygulanır; bütçe her satırı kaplıyorsa (full mod veya yeterince
büyük explicit satır-7 bütçesi) `per_shard = deep_budget` ve her shard tam satır
sayısını eğitir. **A/B kanıtı (1,2 MB gerçek corpus, 2 shard, chunk 2048, aynı
binary'ler):**

| binary | deep_total_rows | deep_bytes | deep_rows_untrained | bpb_merged |
| --- | --- | --- | --- | --- |
| eski (spread her zaman) | 1.176.027 | 749.401 | **426.626 (%36.3)** | 3.265003 |
| yeni (kıtlık-anahtarlı) | 1.176.027 | **1.176.027** | **0** | **3.150492** |

Bounded default (786.432 ≪ 94M satır) spread'i korur — davranış bit-bit öncekiyle
aynı (§12.12 reproduksiyonu geçerliliğini korur).

### 13.3 Smoke'lar (64 KB, tek shard, satır 7 = `-1`)

Düzeltme öncesi ve sonrası birebir: `deep_full_mode=1`, `deep_budget=64226`
(= main_len), `deep_rows_untrained=0`, 1966 adım, bpb 5.96118 → 3.54948 (merged
3.784031), `deadline_stop=0`, ok=1. Tek-shard yolu değişmedi.

### 13.4 R1 — 8 MB gerçek-veriseti tam koşusu (spread bug'ıyla, tamamladı)

Corpus: `build_pretrain_corpus_at_scale.py --target-bytes 8000000` (deterministik,
doc=13.555, byte=8.000.495, sha256=`5ca4d944af8df2b7`) — 96 MB production corpus'unun
aynı havuzundan. Eski binary (`ut_full`), satır 7 = `-1`, chunk 32. SONUÇ
(`/tmp/p8full/out/VERIFY.txt`, exit 0):

```
WALL_S=27687.9  PEAK_RSS_MB=749.6  CKPT_SHA256_16=9ac4067fe908b1d2
ok=1 warm_start_ok=1 soa_shard_count=8 deep_shards=8 deep_bad_shards=0
deep_total_rows=7837839 deep_bytes=7647818 deep_budget=8000495
deep_optimizer_steps=238995 deep_slices=238995 deep_rows_untrained=190021
deep_bpb_first=5.96118 deep_bpb_last=2.452876 deep_bpb_merged=3.162279
deep_gnorm_max=10067.21835 deep_clipped_steps=195119 deep_skipped_nonfinite_steps=0
deep_deadline_stop=0 anti_verbatim_audit_ok=1 ingest_loss=0
```

Kalite: 7.65M satır / 239K adım → **merged 3.162279** — bounded 96MB koşusunun
3.169150'siyle aynı seviye (10 kat satır, 1/12 corpus). Dürüst not: `deep_gnorm_max`
10.067 ve clip oranı %81.6 (195.119/238.995) — bounded 96MB'da 1.826 / %4.1 idi;
8 shard'lık warmup+cosine şekli gradyan normlarını yukarı taşıyor, clip 256 güvenlik
ağı burada kalıcı rescaler rejiminde (nonfinite=0, fail-closed guard'lar tuttu).

**WALL neden 7.7 saat (öngörülen ~45-71 dk değil)?** İki bulgu:
1. **Kaynak-teşhisi (quadratic terim):** `nv3_preopt_diag_step` her optimizer
   adımında her iki Adam bias-correct'i `nv3_pow_int` ile hesaplıyor — naive O(step)
   döngü, 12 diag slice × 2 çağrı = adım başına 24·step çarpma. Global step
   sayacıyla LINEER büyüyen adım-maliyeti → toplamda O(steps²). Bounded 24.6K adımlı
   koşular bunu gizler (ortalama ~17 ms/adım); 239K adımda patlar. Tutarlı model
   (tüm ölçümleri ±%30 içinde açıklar): adım-maliyeti(s) ≈ taban 9.6 ms (32 satır ×
   0.30 ms) + 24·c·s, c ≈ 37 ns → s=239K'da ~221 ms (scan: ~234 ms ✓), bounded
   ortalaması s=12.3K'da ~15 ms (ölçülen 17 ms ✓). R1 duvarının ~25.3K s'i (~%91)
   bu terim. Kernel sayısallığına dokunmak pin/reproduksiyon disiplini gereği bu
   görevin kapsamı dışında — geleceğe not: binary-exponentiation düzeltmesi kendi
   A/B validasyon kampanyasını gerektirir (pow, 8MB full'ü ~7.7 saatten ~40 dk'ya,
   96MB full'ü fizibiliteye indirir).
2. **Süreç-içi ölçüm (read-only /proc heap scan, step_box konumundan):** koşu
   7s40dk'da adım 238.983/239.000'de (%99.8) ve hız sabit 4.27 adım/s (~234 ms/adım
   finalde) — quadratic PATLAMA yok, sabit-oranlı creep; toplam 239K adım ≈ 7.7 saat
   ✓ VERIFY ile tutarlı. Taban maliyet (creep'siz) ~0.30 ms/satır: 1.2MB A/B koşusu
   chunk 2048 ile (575 adım, pow terimi ihmal) 1.176.027 satırı ~350 s'de eğitti.

### 13.5 R2 — 8 MB eksiksiz koşu (düzeltilmiş binary, `untrained=0` hedefi)

SONUÇ: **KABUL KRİTERİ 8 MB ÖLÇEĞİNDE KANITLANDI — `deep_rows_untrained=0`.** R2 ilk
olarak düzeltilmiş-spread/eski-pow binary ile 01:53'te başlatıldı (~8 saat beklenti);
§13.9'un bit-exact pow düzeltmesi pin+smoke+bounded-96MB-checkpoint-hash zinciriyle
doğrulandıktan sonra ~4. saatte durdurulup `ut_fast` ile yeniden koşuldu (bit-exactlik
kanıtlandığından sonuçların aynı olacağı garantili, duvar ~5,4× kısa). R2-fast
(2026-12-03, aynı 8 MB corpus sha256=`5ca4d944af8df2b7`, satır 7 = `-1`, chunk 32):

```
WALL_S=5113.5  PEAK_RSS_MB=767.4  CKPT_SHA256_16=d139119083852e2e
ok=1 warm_start_ok=1 soa_shard_count=8 deep_shards=8 deep_bad_shards=0
deep_total_rows=7837839 deep_bytes=7837839 deep_budget=8000495
deep_optimizer_steps=244936 deep_slices=244936 deep_rows_untrained=0
deep_bpb_first=5.96118 deep_bpb_last=2.29973 deep_bpb_merged=3.170333
deep_gnorm_max=12463.521345 deep_clipped_steps=200987 deep_skipped_nonfinite_steps=0
deep_deadline_stop=0 anti_verbatim_audit_ok=1 ingest_loss=0
```

`deep_bytes = deep_total_rows = 7.837.839` — 8 MB gerçek verisetinin HER satırı
eğitildi (R1'in 190.021 satırlık spread kaybı yok). Kalite: merged **3.170333**
(R1: 3.162279, bounded 96MB: 3.16915 — aynı bant; farklı eğitim-satırı kümeleri
arasında doğrudan karşılaştırma anlamlı değil), bpb_last R1'den iyi (2.29973 vs
2.452876). Dürüst not: clip oranı %82 (200.987/244.936) ve gnorm_max 12.464 —
R1'deki gibi 8-shard warmup+cosine şeklinin kalıcı rescaler rejimi (nonfinite=0,
fail-closed guard'lar tuttu). R2 checkpoint inference'ı (aynı harness, 9 prompt,
gen=96): attractör davranışı sürüyor, fragman dağarcığı R1'den ve bounded'dan farklı
(`nlırıtyırl; anılm?nılm? iğtırl?...`, nll bandı 1.12-1.36) — beklenen: farklı
eğitim baytları farklı çekim havzası. Duvar: 5.113,5 s (85,2 dk) — §13.9 hız
düzeltmesiyle R1'in 27.688 s'inden **5,41×** hızlı.

### 13.6 Full-mode checkpoint'le gerçek inference (prompt→response)

R1 checkpoint (`/tmp/p8full/out/out.npg3`, CKPT_SHA256_16=`9ac4067fe908b1d2`, 239K
adım) ile §12.11/12.12'nin aynı harness'ı (`ai/noema_v3/perf/prompt_response.lir`,
production şekli NV3_P6), aynı 9 prompt, gen=96, seed=1. Verbatim:

| # | prompt | yanıt (ilk ~60B) | nll | prob |
| --- | --- | --- | --- | --- |
| 1 | `Türkiye'de bugün hava` | `rtļr trļtļtrutialnamatitil iğruraranulu attļarnļr tütiterterļutlama üritil etilrļğrur` | 1.55944 | 0.385847 |
| 2 | `Merhaba nasılsın?` | ` iğrutļarļtrutļr tütitil atļurtrļr tütitertialnamatļmura üritil ettyļarnuħaratrļulu` | 1.541128 | 0.396936 |
| 3 | `Ankara'da sabah erken` | `tiln_tatļr trtontrļarļtļr itil etiterlm_yurutlamalu attļarnuħaratļulut vantyļr, birļtü` | 1.511568 | 0.408481 |
| 4 | `Deniz kenarında bir ev` | `trļtļr tütitil iğrutļarnuħatrļr attļartļurtana ytyļr, birļtramalu vartļmuralulmamük` | 1.594658 | 0.383056 |
| 5 | `Yapay zeka sistemleri` | `til ititertiln_tatļr trļtļtrutļarnuħaratļurtrļr attļalralmżmļğrutnamama üritiairlu v` | 1.687335 | 0.396037 |
| 6 | `Bir zamanlar uzak bir köyde` | `rtitil iğrutļarļtrutļr tütitertialnamatļulu attļarnuħaratrļr tütirlm_yurutlana ytyļr,` | 1.482274 | 0.405819 |
| 7 | `The meaning of life is` | `lrļr tütitil iğrutļarnuħatrļr atļurtralm3mçütarmama üritil etilnji ytralanantlamatļmu` | 1.309506 | 0.41058 |
| 8 | `Kitap okumak bana` | `rtļr trļtļtrutialnamatitil iğruraranulu attļarnļr tütiterterļutlama üritil etilrļğrur` | 1.557378 | 0.385939 |
| 9 | `Su hayattır çünkü` | `titil iğrutļarļtrutļr tütitertialnamatļulu attļarnuħaratrļr tütirlm_yurutlana ytyļr, ` | 1.487615 | 0.402369 |

Dürüst değerlendirme (bounded §12.11 değerlendirmesinin R1'e uyarlanması):
(1) Attractör davranışı SÜRÜYOR: #1 ≡ #8 bayt-özdeş, #6 ≈ #9 (aynı fragman, bir
bayt kaymış) — model prompt'tan bağımsız kendi yüksek-olasılık fragmanlarını
üretiyor; semantik prompt-koşulluluk yok. (2) Fragman DAĞARCIĞI bounded ckpt'ten
farklı (`kçrakkğğreki...` yerine `trļtļtrutialnamatitil...`): farklı eğitim
dağılımı (8 MB'ın 7.65M satırı vs 96 MB'tan örneklenmiş 786K satır) farklı bir
çekim havzası seçmiş — beklenen davranış. (3) nll bandı 1.31-1.69 (bounded:
1.03-1.17): R1 kendi ürettiği fragmanlara bounded ckpt'ten daha az güvenli;
bpb_merged neredeyse eşit olsa da (3.162 vs 3.169) nll farklı corpus'larda
karşılaştırılabilir bir metrik DEĞİL (farklı eğitim baytları). (4) İngilizce
prompt bu kez en DÜŞÜK nll'i verdi (1.31; bounded'da en yüksekti) — nll'in
promptlar-arası karşılaştırmasının kırılganlığının ikinci kanıtı. (5) Nadir bayt
sızıntıları bounded'daki `ß` yerine burada `ļ, ħ, ż, ç` — ortografi yine geçerli
UTF-8, morfoloji yine ek-zincirli. R2 checkpoint inference'ı §13.5'e eklenecek.

### 13.7 96 MB tam koşu: dürüst fizik

96 MB corpus = 94.039.031 satır → chunk 32'de ~2.94M optimizer adımı. R1'in
ölçdüğü maliyet yapısıyla (taban ~0.30 ms/satır + adım-sayacıyla büyüyen
bias-correction terimi): taban ~7.8 saat, **pow terimi O(steps²) → ~45 gün** —
96 MB tam geçiş bu host'ta mevcut kernel ile FİZİKEN KOŞULAMAZ (R1 öncesi tahmin
olan "~13.9 saat" yalnız taban maliyeti sayıyordu; ölçüm onu çürüttü). Kod hazır ve
doğru (satır 7 = `-1`, kıtlık-anahtarlı spread); engel zaman. Production yolu:
(a) `nv3_pow_int` → binary exponentiation (O(log step)) — sayısal A/B kampanyasıyla,
sonrasında 96MB full ≈ taban maliyet (~8-14 saat, tek çekirdek) olur; (b) async job
kuyruğu (senkron 600 s akışı default bounded modda kalır). Bu bölüm "Ölçmeden
İddia Yok" ilkesinin kendine uygulandığı yerdir: 45 dk tahmini ölçümle 7.7 saat
çıktı; 13.9 saat tahmini de aynı pow terimiyle haftalar mertebesine çıktı.

**GÜNCELLEME (§13.9):** (a) yolu uygulandı — hem de binary exponentiation'dan daha
güçlüsü: bit-exact artımlı pow cache'i (O(log step) değil O(1)/adım, sayısal A/B
kampanyası GEREKMEDİ çünkü checkpoint hash'i bit-bit aynı kaldı). 45 günlük pow
terimi sıfırlandı; 96 MB tam koşu artık yalnız taban maliyet: R2-fast'in ölçtüğü
~0,65 ms/satır tabanla 94,04M satır ≈ **~17 saat tek çekirdek** — sandbox oturum
ömrünü hâlâ aşar (async job production yolu geçerli), ama fiziken koşulan R2-fast
ile kanıtlı fizibil bir iş.

### 13.8 Regresyon durumu

Değişiklik yalnız `ai/noema_v3_upload_trainer.lir`'de (full-mode parse + budget +
deadline + warmup-min-1 + kıtlık-anahtarlı spread + `deep_full_mode` print); kernel
(`noema_v3_trainer/preopt/ek_hnb`) değişmedi. Bu commit'te ölçüldü: suite **231/0**
(612.5 s), locked pin `SOA_BPB=7.987905` iki yolda da (legacy + sliced-1024) bit-exact
✓, 64KB smoke metrikleri düzeltme öncesi/sonrası birebir ✓, bounded default yol
değişmedi (§13.2b). R2 sonrası suite + pin yeniden koşulup sonuç §13.5'e eklenecek.

### 13.9 Hız düzeltmesi: bit-exact artımlı bias-correction pow cache'i

İstek: "eğitim kalitesini düşürmeden hızını artır." §13.4'ün teşhis ettiği quadratic
terim (`nv3_pow_int` naive O(step) döngüsü, adım başına 12 diag slice × 2 çağrı =
24·step çarpma → toplamda O(steps²)) kaldırıldı. §13.7'nin önerdiği binary
exponentiation (O(log step), sayısal A/B kampanyası gerektirir) yerine **daha güçlü
bir çözüm: artımlı cache (O(1)/adım) ve KANITLANMIŞ bit-exactlik** — A/B kampanyası
gerekmedi, çünkü sayısallık hiç değişmedi.

**Mekanizma.** `nv3_pow_int(base, t)` = `acc=1.0; acc *= base` × t — sabit işlem
sırası. Cache invariantı: `pow_box = (0.9^s, 0.98^s)`, `pow_step_box = s`. Adım
sayaç anahtarı tutarsa (`s == prev_step`) ilerleme tam olarak naive döngünün bir
sonraki çarpımıdır: `0.9^(s+1) = 0.9^s · 0.9` — aynı işlem dizisinin devamı, yani
bit-bit aynı f64. Anahtar uyuşmazsa (warm-start, elle step yazımı) naive döngüye
düşer ve cache'i yeniden anahtarlar; başlangıç `beta^0 = 1.0` naive ile aynı.
Pow'lar optimizer adımı başına tek sefer hesaplanır (`nv3_trainer_apply_grads_tele`),
12 diag dilim `tr.pow_box`'tan okur (eskiden 24 naive çağrı/adım). Değişen dosyalar:
`noema_v3_preopt.lir` (yeni `nv3_preopt_diag_step_bcf` — pow'ları parametre alır;
eski `nv3_preopt_diag_step` imzası ve davranışı korunur, pow'ları naive hesaplayıp
bcf'e delege eder) ve `noema_v3_trainer.lir` (struct'a `pow_box`/`pow_step_box`,
create/free, cache bloğu, `apply_diag_slice` → bcf). LIR kısıtları: 8-parametre
tavanı (pow'lar parametre yerine `tr.pow_box` üzerinden geçer) ve immutable-struct
alan yazımı yasağı (pointer `let` bağlaması — `sb` ile aynı şekil).

**Bit-exactlik kanıt zinciri (hepsi bu commit'te ölçüldü):**
1. Locked pin: yeni `sds` binary ile `ai/noema_v3/corpus_locked/train_soa` →
   `SOA_BPB=7.987905` hem legacy (`1 0`) hem sliced (`1 1024`) yolda ✓.
2. 64KB full-mode smoke: TÜM metrikler düzeltme öncesiyle birebir — 1966 adım,
   bpb 5.96118 → 3.54948, merged 3.784031, untrained=0, deadline_stop=0 ✓.
3. **Altın standart — bounded 96MB production koşusu: `CKPT_SHA256_16 =
   1f53dba8c03fb10c`, §12.12'nin checkpoint hash'iyle AYNI.** Tüm deep metrikleri
   bit-bit: merged 3.16915, bpb_first 5.96118, bpb_last 2.125247, gnorm_max
   1825.777725, clipped 1004/24656, nonfinite 0, 92/92 shard, deadline_stop 0 ✓.
4. Inference: yeni `pr` binary ≡ eski binary — `Su hayattır çünkü` prompt'una yanıt
   bayt-özdeş, nll=1.122239 ✓.
5. Suite: **231/0** (630,5 s) ✓.

Kalite tanımı gereği korunmadı — **değişmedi**: aynı bitler, aynı checkpoint hash'i,
aynı yanıtlar. Hız, ölçülen:

| koşu | eski wall | yeni wall | kazanç |
| --- | --- | --- | --- |
| bounded 96MB (24.656 adım) | 566,1 s | **401,3 s** | **1,41×** |
| 8MB full (239K/245K adım) | 27.687,9 s (R1) | **5.113,5 s (R2-fast)** | **5,41×** |
| 96MB full (2,94M adım, §13.7) | ~45 gün (pow terimi) | ~17 saat (yalnız taban) | ~64× |

Quadratic terim adım sayısıyla BÜYÜDÜĞÜ için kazanç adım sayısıyla artar: bounded
24,6K adımda 1,41×; 239K adımda 5,41×; 2,94M adımda (96MB full) pow terimi
~45 günden ~0'a iner ve koşu taban maliyete oturur — §13.7'nin "fiziksel
impossibilite" hükmü kalkar, geriye yalnız async-job production yolu kalır
(senkron 600 s kontratı default bounded modda korunur; bounded yol da %29 hızlandı).

**R2-fast notu (§13.5).** R2'nin eski binary'li koşusu, düzeltme smoke+pin ile
bit-exact doğrulandıktan sonra ~4. saatinde durduruldu ve `ut_fast` ile baştan
koşuldu — bit-exactlik kanıtlandığından kaybedilen ilerleme sayısal bilgi taşımıyordu
(sonuçlar garanti aynı, duvar 5,4× kısa). R2-fast sonucu: `deep_rows_untrained=0`,
`deep_bytes=deep_total_rows=7.837.839`, merged 3.170333, WALL 5.113,5 s — §13.5'te
tam döküm. Kalan yavaşlık taban maliyettir (fwd/bwd + 30-slice NS apply, ~20 ms/adım
chunk 32'de) ve bu görevin "kaliteyi düşürmeden" kapsamı dışında kernel değişikliği
gerektirir (her biri kendi A/B kampanyasını hak eder: ns_steps, chunk büyütme, fp32).

**Regresyon durumu (§13.8'in güncellemesi).** Bu commit'te kernel dosyaları
(`noema_v3_preopt.lir`, `noema_v3_trainer.lir`) DEĞİŞTİ, ancak sayısallık değişmedi:
pin iki yolda bit-exact, bounded 96MB checkpoint hash'i §12.12 ile aynı, inference
bayt-özdeş, suite 231/0. `nv3_preopt_diag_step`'in dışa dönük imzası ve davranışı
korundu (yeni bcf varyantı ek fonksiyon); `Nv3EkHnbTrainer` yalnız
`nv3_trainer_create` içinde kurulduğu için yeni alanlar tüm çağırıcılarda otomatik
başlatılır (17 dosya `nv3_trainer_create` kullanır, hiçbiri struct'ı elle kurmaz).

## Bölüm 14 — Proje geneli darboğaz denetimi (2026-12-03)

### 14.1 İstek ve yöntem

İstek: "Projedeki bütün darboğazları bul ve düzelt." Yöntem ölçüm-önce: production
bounded 96MB koşusu progress-dosyası aşama zaman damgalarıyla enstrümante edildi
(`ai/noema_v3/perf/run96p.py` (bu commit'te repoya alındı) — run96.py'nin stdin satır 5'ine "-" yerine gerçek yol veren
kopyası + 0,2 s'de bir aşama geçişlerini damgalayan gözlemci; `nv3_ut_write_progress`
salt yan-kanal I/O'dur, sayısallığa dokunmaz). Adım-içi ayrışma §11.2'den, full-mod
duvarı R2-fast'ten (§13.5), tek-iş tepe belleği `RUSAGE_CHILDREN` ile ölçüldü.
Enstrümante koşu aynı zamanda ÜÇÜNCÜ bağımsız bit-exact reproduksiyon oldu:
`CKPT_SHA256_16=1f53dba8c03fb10c`, merged 3.16915 (§12.12/§13.9 ile aynı).

### 14.2 Production yolu faz dekompozisyonu (bounded 96MB, wall 411,3 s)

| faz | süre | pay | içerik |
| --- | --- | --- | --- |
| okuma + UTF-8 doğrulama (96MB) | 0,8 s | %0,2 | sorun değil |
| graf inşası (`nv3_syn_build_from_utf8`) | 50,1 s | %12,2 | atom intern + bigram/trigram/4-gram + heapsort'lar (O(n log n) doğrulandı) |
| nv3g kayıt + stream pack + shard-meta | 22,8 s | %5,5 | ~1,26 GB shard dosyası yazımı + geri okuyup sha256 |
| **deep pass** (92 shard, 24.656 adım) | **305,6 s** | **%74,3** | 12,4 ms/adım: fwd/bwd ~%51 + apply ~%29 + shard yükleme/doğrulama ~%15-20 (§11.2 oranları) |
| window pass + audit + kayıt kuyruğu | 32,0 s | %7,8 | 128 adım × 512B window (~250 ms/adım) + anti-verbatim audit + checkpoint; SAYISAL anlamlı (ckpt'ye girer) |

Deep pass'in kendi içi (§11.2 + bu denetim): fwd/bwd ~156 s, apply ~89 s
(NS ~%40 + eleman-bazlı ~%60), soa_load (shard başına tam unpack + doc-başı FNV
doğrulaması, ~0,5 s × 92) ~46 s.

### 14.3 Düzeltilen darboğazlar (ölçümlü)

1. **Quadratic bias-correction pow terimi — commit `25e16c2` (bu denetim döngüsünün
   büyük kazanımı).** Adım başına 24 naive O(adım) `nv3_pow_int` çağrısı → O(steps²).
   Bit-exact artımlı cache ile O(1)/adım. Ölçülen: bounded 566,1→401,3 s (1,41×);
   8MB full 27.688→5.113 s (**5,41×**); 96MB full extrapolasyonu ~45 gün→~17 saat.
   Kalite bit-bit korundu (checkpoint hash'i aynı — §13.9 kanıt zinciri).
2. **Test suite runner'ı: bellek kapısı + opt-in paralellik + deterministik
   transkript (bu commit).** Ayrıntı ve dürüst sonuç §14.4'te.

### 14.4 Test suite: paralelleştirme DENENDİ, ÖLÇÜLDÜ, varsayılan reddedildi

Sıralı duvar 630 s (231 iş × ~2,7 s; iş başına zig derlemesi baskın). İki paralel
deneme (jobs=2) yapıldı ve İKİSİ DE bu host'u thrash'e soktu: MemAvailable 28-85
MB'a düştü (swap yok), basit `ps`/`pkill` bile dakikalarca yanıtsız kaldı; koşular
öldürülüp denetim sıfırlandı. Kök neden ölçüldü: **TEK bir noema `lir run` işi
~1,8 GB tepe RSS kullanıyor** (import grafiğinin zig derlemesi) — 3,9 GB host'ta
iki ağır derleme ASLA örtüşemez; başlatma-anı bellek kapısı yarışı kapatmıyor
çünkü ayak izi başlatmadan SONRA ~1 s içinde büyüyor.

Sevkedilen çözüm (`ai/run_tests.py`): (a) iş havuzu + `LIR_TEST_JOBS` (varsayılan
**1** — bu host'un ölçülü gerçeği; ≥8 GB host'larda 2 önerilir), (b) her iş
başlatmadan önce `/proc/meminfo` MemAvailable kapısı (`LIR_TEST_MIN_MB`, varsayılan
2560 MB = 1,8 GB tek-iş tepesi + baş payı; 300 s failsafe), (c) transkript
DETERMİNİSTİK: sonuçlar bitiş sırasıyla değil keşif sırasıyla yazdırılır (paralel
koşuda da transkript sıralı koşuyla aynı), (d) `.expected`/`// backends:`/`// opt:`/
`// max-steps:` semantiği aynen korundu. Doğrulama: jobs=1 ile **231/0**, duvar
615,6 s (sıralı taban çizgi 630 s — runner değişikliği davranış değiştirmez).

Suite duvarının GERÇEK düzeltmesi runner'da değil derleyicide: her iş aynı import
grafini yeniden derliyor — `lir`'ye derleme önbelleği (content-hash'li) iş başına
~1-2 s'yi ~0'a indirir. Derleyici projesi; oturum kapsamı dışında, dürüstçe not.

### 14.5 Denetlenip BİLEREK değiştirilmeyenler (gerekçeli)

| bileşen | ölçülen maliyet | hüküm |
| --- | --- | --- |
| deep fwd/bwd | bounded ~156 s; full-modda baskın | Üretilmiş kodun skaler f64 verimi. Derleyicide zaten iki optimizasyon var: fused softmax-CE (`perf/softmax_ce_fusion.lir`, FUSE_MISMATCH=0 pinli) ve f64 xmm register cache (`perf/fp_xmm_cache.lir`, FPX_MISMATCH=0 pinli). Sonraki kaldıraç codegen otomatik-vektörizasyonu: proje ölçeği + "stale GPR home" riski fp_xmm_cache belgesinde kayıtlı. Bit-exact disiplini kernel algoritma değişikliğini yasaklar. |
| deep apply | ~89 s / 3,9 ms/adım | NS gram + eleman-bazlı Adam ≈ içkin skaler flops (~3M flops/adım doğrulandı). Dilim-başı yinelemeli `all_finite` taraması ~0,3 s — ihmal; guard fail-closed politika, sökülemez. |
| graf inşası | 50,1 s | Quadratic hotspot YOK (sortlar heapsort O(n log n), kod doğrulandı); token-başı skaler hat (intern + 3 n-gram geçişi). Radix-sort takası çıktı-özdeş olurdu ama tahmini kazanç bounded duvarının ≤%5'i — risk/değer oranı kötü. |
| pack + shard-meta | 22,8 s | fnv1a64'ın pack'te (dmh) ve write'ta (ck) AYNI baytlar için iki kez hesaplanması ~0,6 s — `nv3_soa_write` jenerik çağırıcılara hizmet ettiği için alan-anlamı değişikliği riski > kazanç. One-shot `@sha256` geri-okuması ~10 s — düzeltme incremental digest builtin'i gerektirir (§4'te zaten izleniyor). |
| soa_load tam-shard doğrulaması | ~46 s (bounded) | Bilerek fail-closed: manifest + doc-başı FNV her yükleyişte. Bütçe-öneki doğrulamaya gevşetmek bozulma davranışını değiştirir — politika kararı, darboğaz değil. |
| window/audit kuyruğu | 32,0 s | Sayısal anlamlı (quick pass ckpt'ye girer, npg_steps 24784=24656+128); kaldırılamaz. |
| server (`apps/noema-chat`) | — | Mimarî: 600 s senkron kontrat. Bounded sığar (411 s < 465 s deadline guard < 600 s); full-mod async job ister (§13.7 önerisi geçerli). Server'da yanıt cache'i, önceden-derleme ve timeout'lar zaten var. |
| chunk büyütme (full-mod duvarını ~4× indirir) | — | Sayısallık DEĞİŞİR (daha az optimizer adımı; §7: adım sayısı kaliteyi belirler). Kalite A/B kampanyasız yasak; 8MB A/B harness'ın temsilsizliği §11.3'te kanıtlı. |
| bellek | bounded 626 MB, full-8MB 767 MB, tek test derlemesi 1,8 GB | Host kısıtı RAM (3,9 GB, swap 0); disk bol (18 GB boş). Eğitim tarafı rahat, derleyici tarafı sınırda. |

### 14.6 Sonuç

Bu döngüde düzeltilen: quadratic pow terimi (full-mod 5,41×, bounded 1,41×, kalite
bit-bit aynı) ve suite runner (bellek kapısı + deterministik paralel altyapı +
dürüst varsayılan). Kalan en büyük kaldıraç LIR derleyicisinde (vektörizasyon +
derleme önbelleği) — ikisi de kendi validasyon kampanyasını gerektiren projeler;
"Ölçmeden İddia Yok" gereği bu denetim hiçbirini ölçüm kanıtı olmadan uygulamadı.

## Bölüm 15 — Struct-literal sızıntısının giderilmesi: retention kanıtı + free yerleşimi (2026-12-03)

### 15.1 Sorun

Full-mod eğitiminde RSS pencere başına lineer büyüyordu (+10 MB / 2048-slice
penceresi; 130→180 MB) ve `ms_per_step` pencere içinde 10,24→12,92 ms'e
çıktı (adım başına ~2,5 KB canlı blok birikiyor; allocator baskısı + cache
kirliliği). M3 yaprak probu (`perf/mem_bisect.lir`, mod 3) sızıntıyı izole
etti: 0,33 MB/s saf lineer büyüme, duvar süresinden bağımsız.

### 15.2 Kök neden — iki aşırı-muhafazakâr kanıt

**A) `fnRetainsArgs` (kor/opt.zig):** "parametre-türevi değer çağrıdan
sağ çıkabilir mi?" sorusunu 54 struct-alloc'lu fonksiyonun 41'inde RETAINS
diye cevaplıyordu; çağıran taraf bu fonksiyonlara geçen struct literal'leri
serbest bırakamıyordu:

1. Her `store_local` escape sayılıyordu — oysa belgelenmiş
   native-addr-miscompile workaround'ü (`var st = st_in`, alanları isimle
   oku; `ai/noema_v3/native_addr_miscompile_repro.lir`) tam bu şekilde ve
   bütün NOEMA kernel callee'lerinde var.
2. Küçük skaler allowlist dışındaki her builtin escape sayılıyordu:
   `call_read_byte`, `call_string_len`, `call_checked_*`, dosya I/O —
   corpus okuma zincirindeki her fonksiyon RETAINS.
3. `deref_load/load_mem/field_access` dest'leri alias setini büyütüyordu;
   `row.W = st.W` (shard'a dış işaretçi) FIELD_STORE escape'i oluyordu.
4. Skaler parametreler (`rows: i64`, `lr: f64`) de alias tohumluyordu;
   `opt.rows = rows` literal içine skaler yazımı escape sayılıyordu.

**B) `scanLocalStructUses`:** serbest bırakılabilir literal taraması
`store_local`'ı OTHER_OP diye eliyordu (`var s = S{...}` biçimi hiç
serbest bırakılamıyor) ve tanım-bloğu dışındaki her kullanım CROSS_BLOCK
ile eliyordu (preheader'da kurulan, döngü gövdesinde tüketilen `sw_params`
gibi wrapper'lar çağrı başına sızıyor).

### 15.3 Düzeltme (derleyici; kor/ir.zig + ir_gen.zig + sema.zig + kor/opt.zig)

1. **Slot-taint fixpoint** (`fnRetainsArgs`): `store_local` artık escape
   değil, slot'u taint'liyor; tainted slot'tan `load_local` alias setine
   geri giriyor (`var st = st_in ... return st` RET kuralıyla yakalanıyor).
   Taint bitmap'in göremediği tek kaçış slot ADRESİNİN çerçeveden çıkması:
   tainted slot'a `addr_of/alloca` → RETAINS. Slot-0'a (closure env
   konvansiyonu) store → RETAINS. Taint monoton: slot'un ilgisiz
   değişkençe yeniden kullanımı yalnız over-taint (daha çok RETAINS,
   asla daha az).
2. **`param_ptr_mask`** (IRFn): sema bildirilen parametre tipini param
   AST düğümüne yazıyor (`node_types[p]`), IRGen pointer-benzeri
   (ptr/string/struct/array/map/chan/fn/tuple/unknown) parametreler için
   mask bit'i set ediyor; skaler parametreler (i64/f64/bool/enum) alias
   tohumlamıyor. Sema yoksa maske 0xFF (eski davranış).
3. **Local-literal merge:** alias'ın fonksiyonun KENDİ struct literal'ine
   (`call_malloc(struct_alloc)` dest'i; `S{ m = m }` wrapper'larının
   lowering'i) field_store/deref_store/store_mem ile yazılması escape
   değil — literal alias setine katılıyor ve kendi kaçış yolları (ret,
   değer-olarak-store, parking builtin, retaining callee, addr-taken slot)
   aynı kurallarla denetleniyor. Literal kaçmıyorsa içindeki referans
   çerçeveyle/callee'nin kendi free'siyle ölüyor; kaçan-ama-erişilemeyen
   literal serbest bloğu gözleyemez. Escape denetimleri src1 ∈ locals
   store'larında artık ateşlemiyor. Builtin sınıflandırması: yalnız
   park/destroy edenler (map_*, array_push/set/free, chan_send, atomic_*,
   call_free) RETAINS; içerik-okuyanlar (read_byte, string_len, checked_*,
   I/O, memcpy/memset, sha256, print) değil.
4. **`growAliases` + `scanLocalStructUses` slot-flow:** `var s = S{...}`
   park'ı ve reload'u benign kullanım (addr-taken slot guard'ıyla);
   in-block free artık bu biçime de giriyor.
5. **Free-at-exit fallback (`scanForExitFree`):** kullanımları bloklar
   arası yayılan (CROSS_BLOCK) ama TÜMÜ benign olan literaller için her
   `ret`'in hemen öncesine `call_free` — dominans filtresiyle (yalnız def
   bloğunun domine ettiği ret'ler; def bloğunda yalnız def sonrası).
   Çağrı başına en çok bir ret çalışır → free en çok bir kez; ret'e
   ulaşmayan yol (tuzak, sonsuz döngü) yalnız sızdırır (güvenli). Erken
   hata-ret'leri (def öncesi) domine edilmediği için atlanır
   (NonDominatingDef doğrulayıcı hatası böyle önlendi).

**Sağlamlık çekirdeği:** serbest bırakılan bloğun İÇİNE işaret eden bir
pointer'ın yaratılma noktaları iki tarafta da kapalı — çağıran tarafında
`scanLocalStructUses` literal'in değer-olarak store'unu STORE_AS_VALUE ile
eliyor, callee tarafında `field_store src2=STRONG-alias` RETAINS işaretler.
Bu yüzden bloktan yüklenen sözcükler (WEAK) dış işaretçi ya da skalerdir;
bırakılan WEAK propagasyonu bloğu geri getiremez.

### 15.4 Ölçümler (solo, 2-core host, Zig 0.13, ReleaseFast)

| gösterge | eski | yeni | Δ |
| --- | --- | --- | --- |
| OPTDBG RETAINS (trainer / mb) | 41 / 20 | 3 / 3 | kalanlar gerçek: init fn'leri literal DÖNDÜRÜYOR (preopt_matrix_init, diag_init, ek_hnb_create) |
| inserted frees (mb) | 22 | 83 | fwd_bwd_acc 7/8 · top_fwd_bwd 7/7 · run_soa_chunked 7/7+exit · hier_bwd 4/4 · apply_grads_tele 5/5 · swiglu_bwd 3/3 · main 22/23 |
| M3 prob RSS eğimi (6000 iter) | 0,332 MB/s | 0,0785 MB/s | **−%76**; duvar 55,0 s (nötr) |
| budget-200k (8 MB corpus) | 81,4 s / 59,9 MB | 75,1 s / 52,9 MB | **−%7,7 duvar, −%11,7 RSS**; CKPT `cf62f4d542ba0f17` bit-bit aynı |
| 96 MB bounded (production) | 405,5 s / 625,9 MB | 396,0 s / 625,9 MB | **−%2,3**; CKPT `1f53dba8c03fb10c` bit-bit aynı |
| suite | 231/0 | 231/0 | native+vm+c, LIR_TEST_JOBS=1 |

Kalan sızıntı sınıfı (0,0785 MB/s): callee'nin YENİ allocate edip
DÖNDÜRDÜĞÜ struct'lar (`let fb = nv3_ek_hnb_fwd_bwd_acc(...)` —
Nv3FoldStats) çağıran tarafında hiç serbest bırakılmıyor; call-dest
sahipliği takip işi. Follow-up: returns-fresh sınıflandırması + çağıran
serbest bırakması.

### 15.5 Teşhis kapıları (env-gated, sıfır maliyet; LIR_CG konvansiyonu)

- `LIR_OPTDBG_STRUCTS=1`: fn başına `OPTDBG[fi] isim vregs=… struct_allocs=… inserted_frees=… status=…` tablosu (stderr).
- `LIR_OPTDBG_WHY=1`: `WHY[fi] sebep op=… b/i/src/callee` (retention nedeni) + `SCANWHY[fi] v=… sebep` (free eleme nedeni).

### 15.6 Tekrar üretim

```
PATH=/tmp/zigbin:$PATH zig build -Doptimize=ReleaseFast
./zig-out/bin/lir build ai/noema_v3_upload_trainer.lir -O2 --backend=native -o /tmp/ut_new
./zig-out/bin/lir build ai/noema_v3/perf/mem_bisect.lir   -O2 --backend=native -o /tmp/mb_new
# RSS eğimi: python3 /tmp/rss_run.py /tmp/mb_new 6000   (VmRSS /proc örneklemesi, mod 3)
# A/B:       python3 /tmp/run_ab.py /tmp/ut_new /tmp/e1 /tmp/p8full/corpus8.tr.txt 200000
# 96 MB:     python3 ai/noema_v3/perf/run96.py /tmp/ut_new /tmp/r96new
# corpus:    python3 ai/noema_v3/build_pretrain_corpus_at_scale.py --pool-file \
#              ai/noema_v3/pretrain_pool_snapshot.txt --out <yol> --target-bytes 8000000|96000000
```

## Bölüm 16 — Returns-fresh sınıflandırması: çağıran tarafında döndürülen struct'ların serbest bırakılması (2026-12-03)

### 16.1 Sorun (§15.4'ün bıraktığı follow-up)

§15, fonksiyon-içi struct-literal sızıntısını retention kanıtı + free
yerleşimiyle giderdi (mb inserted frees 22→83, M3 RSS eğimi −%76). Kalan
sızıntı sınıfı (0,0785 MB/s) **sahipliğin çağrı sınırını geçtiği** durumdu:
bir callee YENİ bir struct allocate edip DÖNDÜRÜYOR (`let fb =
nv3_ek_hnb_fwd_bwd_acc(...)` → `Nv3FoldStats`), çağıran tarafında bu
call-dest hiç serbest bırakılmıyordu. Mevcut kanıt yalnız `.call_malloc`
(struct-literal) dest'lerini aday görüyor, `.call` dest'lerini atlıyordu.

### 16.2 Kök neden — iki eksik kanıt

1. **Aday kümesi çok dardı.** `freeLocalStructsInFn` yalnız literal
   `@malloc`/struct-alloc dest'lerini (`is_local_lit`) tarıyordu. Bir
   `.call`'ın dest'i, callee taze (fresh) bir struct döndürse bile aday
   değildi.
2. **Free yerleşimi aynı-blokla sınırlıydı.** `scanLocalStructUses` def ile
   son kullanım farklı bloklardaysa (`CROSS_BLOCK`) adayı eliyordu — döngü
   gövdesinin bitişik bloklara bölündüğü yaygın şekli reddediyordu.

### 16.3 Düzeltme (derleyici; kor/opt.zig)

- **`fnReturnsFreshOnly(module, fi, retains)`** — bir callee'yi "yalnız taze
  struct döndürür" olarak sınıflar: (a) `retains[fi]==false` (hiçbir
  argümanını/param-türevini tutmuyor), (b) ≥1 `call_malloc`(struct_alloc,
  arg_count==1) literal'i var, (c) **tüm** `ret`'leri bir literal'i döndürüyor
  (skaler/karışık ret → false), (d) `fnFreshLiteralsEscape==false`.
- **`fnFreshLiteralsEscape`** — literal-kümesi tohumlu bir alias fixpoint'i:
  taze literal, literal-OLMAYAN bir memory'ye `store_mem`/`field_store`/
  `deref_store` ile yazarsa, retaining/çözümlenemeyen bir call'a geçerse,
  parking builtin'ine girerse veya adresi alınmış (`addr_taken`) tainted bir
  slot'a akarsa **escape=true** (serbest bırakmak use-after-free olurdu).
  `ret` ile çıkış serbest (sahiplik çağırana geçer — zaten istediğimiz bu).
- **`freeProvenLocalStructs`** — her fonksiyon için bir `fresh_ret[]` dizisi
  hesaplayıp `freeLocalStructsInFn`'e geçirir. Aday kümesi genişler:
  `is_local_lit` **VEYA** `is_fresh_call` (`.call`, dest≠0, callee
  `fresh_ret`). Tarama/exit-free yollarında defining `.call` da `.call_malloc`
  gibi "kullanım değil" sayılır. Çağıran tarafında bu callee'nin döndürdüğü
  struct, çağıranın kendi lokal literal'i gibi serbest bırakılır.
- **`buildDefChain` (same-block kısıtının kaldırılması)** — def bloğundan
  **tek-öncüllü (single-predecessor)** kenarlarla erişilen bloklar bir
  "zincir" oluşturur; zincir içine yerleştirilen free, def'in frekansıyla
  birebir aynı sıklıkta koşar. Zincir bloğuna geri-kenar (backedge) girmesi
  ona ikinci bir öncül verir ve zinciri orada bitirir — bu hem
  yeniden-tanımsız çalışmayı (double free) hem iç-içe döngü frekans
  uyumsuzluğunu eler. `scanLocalStructUses` artık kullanımları zincir içinde
  takip eder, en derin zincir bloğunun son kullanımından sonrasına yerleştirir.
  Tüm mevcut soundness filtreleri (son-kullanım, benign-use taraması,
  dominatörlü exit-free, NonDominatingDef dominasyon şartı) aynen korunur.

Kod üretimi değişmez; yalnız free yerleşimi genişler. §16.5'teki teşhis
kapıları env-gated, varsayılan kapalı, sıfır maliyet.

### 16.4 Ölçümler (solo, 2-core Xeon 2.60GHz, 3939MB RAM swap 0, Zig 0.13, ReleaseFast)

| gösterge | v12 (§15) | n17 (returns-fresh + zincir) | Δ |
| --- | --- | --- | --- |
| inserted frees (mb, toplam) | 83 | **107** | **+24** |
| — çağıran-tarafı kazanımlar | run_soa 2 · run_soa_chunked 0 · eval_soa_ece 2 · main 22 · load_npg 1 · gen_utf8 3 · gen_utf8_khg 3 | run_soa **8** · run_soa_chunked **4** · eval_soa_ece **7** · main **27** · load_npg **3** · gen_utf8 **4** · gen_utf8_khg **4** | +6 ·+4 ·+5 ·+5 ·+2 ·+1 ·+1 |
| budget-200k (8 MB corpus) | 75,1 s / 52,9 MB | 76,1 s / 52,9 MB | nötr (gürültü); CKPT `cf62f4d542ba0f17` **bit-bit aynı** |
| 96 MB bounded (production) | 396,0 s / 625,9 MB | **383,5 s** (386,9 + 380,2 ort) / 625,9 MB | **−%3,2** (eski 405,5'e göre −%5,4); CKPT `1f53dba8c03fb10c` **bit-bit aynı** |
| 8 MB full-mod (production) | 5113,5 s (orijinal eski ref) | **3384,8 s** · RSS ~211 MB'de plato · EXIT 0 | **−%33,8** (kümülatif: v12 + returns-fresh); CKPT `d139119083852e2e` **bit-bit aynı** |
| suite | 231/0 | **231/0** | native+vm+c, LIR_TEST_JOBS=1, solo (259 s) |

Not: `nv3_ek_hnb_fwd_bwd_acc` kendi 8 literal'inden 5'ini serbest bırakır
(kalan 3'ü döngü-taşınır liveness — `hier_bwd`'a `ctx` olarak akar, doğru
şekilde dokunulmadı); ama onun **taze döndürdüğü** `Nv3FoldStats` artık
çağıranlarında (`run_soa_chunked` 0→4, `run_soa` 2→8) serbest bırakılıyor —
+24'ün kaynağı tam olarak §15.4'ün işaret ettiği sahiplik-aktarımı sınıfı.
Zincir genelleştirmesi mb üzerinde ek free getirmedi (returns-fresh tek
başına zaten 107); same-block kısıtını kaldıran, ses, diğer IR şekillerine
yönelik bir genişletme olarak eklendi ve tüm gate'lerden geçti.

**Full-mod izolasyon uyarısı (dürüstlük):** 3384,8 s sayısı **kümülatiftir**
(v12 §15 + bu bölümün returns-fresh katkısı birlikte). Temiz, izole bir
v12-only full-mod baseline'ı hiç tamamlanmadı: a675d1e üzerindeki ilk doğrulama
koşusu, ben aynı 2-core host'ta eşzamanlı derleme/ölçüm yaparken kirlendi
(adım hızı ~31 adım/s'e boğuldu, solo n17 ~83 adım/s) ve geçersiz sayılıp
öldürüldü. Bu yüzden full-mod'daki kazanımın ne kadarının yalnız returns-fresh'e
ait olduğunu **ayırt edemiyoruz**; ayırt etmek ~3400 s'lik ikinci bir solo v12
koşusu gerektirir. Kesin izole edilen production kazanımı **bounded 96 MB**'dır:
v12 396,0 s → n17 383,5 s (iki solo koşu: 386,9 + 380,2), her ikisi de bit-exact
`1f53dba8c03fb10c`. Full-mod için doğrulanan: tamamlanır (EXIT 0), golden
`d139119083852e2e` ile bit-bit aynı, RSS sınırlı (~211 MB plato, sızıntı yok),
duvar eski orijinal referansın (5113,5 s) altında.

### 16.5 Teşhis kapıları (env-gated, sıfır maliyet)

§15.5'tekilere ek olarak:
- `LIR_OPTDBG_HOIST=1`: `HOISTDBG loops_considered/loops_hoisted/accesses_rewritten` (bounds-hoist özeti).
- `LIR_OPTDBG_CHECKS=1`: fonksiyon başına `CHKDBG[fi] isim checked=N unchecked=M` (deref_load/deref_store/load_mem/store_mem/field_access/field_store sayımı).

### 16.6 Tekrar üretim

```
PATH=/tmp/zigbin:$PATH zig build -Doptimize=ReleaseFast
./zig-out/bin/lir build ai/noema_v3_upload_trainer.lir -O2 --backend=native -o /tmp/ut_n17
./zig-out/bin/lir build ai/noema_v3/perf/mem_bisect.lir   -O2 --backend=native -o /tmp/mb_n17
# free dökümü: LIR_OPTDBG_STRUCTS=1 ./zig-out/bin/lir build <lir> -O2 --backend=native -o /tmp/x 2>/tmp/why.txt
# suite:       LIR_TEST_JOBS=1 python3 ai/run_tests.py        (231/0)
# budget-200k: python3 /tmp/run_ab.py /tmp/ut_n17 /tmp/e1 /tmp/p8full/corpus8.tr.txt 200000
# 96 MB:       python3 ai/noema_v3/perf/run96.py /tmp/ut_n17 /tmp/e96n17
# full-mod:    python3 /tmp/run_full_mon.py /tmp/ut_n17 /tmp/fulln17 /tmp/p8full/corpus8.tr.txt
```

## Bölüm 17 — fwd yolu darboğaz teşhisi: deref/field bounds-check'leri native'de hiç elide edilmiyor (2026-12-03)

### 17.1 İstek ve yaklaşım

§16 sonrası kalan en büyük kalem, production adım süresinin ~%72'si olan
**fwd yolu** (lever b). Fault-probe (§16 öncesi) mmap/allocator-churn
hipotezini elemişti (44 minor fault/iter), yani süre fwd-içi hesaptan
geliyordu. Bu bölüm o sürenin nereye gittiğini ölçer ve beklenmedik, büyük
bir codegen boşluğu bulur.

### 17.2 Ölçüm yöntemi (env-gated, geçici; sonra revert edildi)

`optimize()` sonuna, yalnız `LIR_UNSAFE_NO_CHECKS=1` ile açılan, **tüm**
`deref_load/deref_store/load_mem/store_mem/field_access/field_store`'u
`unchecked_access=true` yapan ölçüm-amaçlı (güvensiz, sevk edilmedi) bir pass
eklendi. Amaç: bounds-check'leri tamamen kaldırmanın fwd'deki **tavan**
kazancını ölçmek. Pass ölçümden sonra geri alındı; üretim derlemelerinde yok.

### 17.3 Bulgu 1 — native backend flag'i bu 4 op için YOK SAYIYOR

Ölçüm pass'i IR'de `nv3_ek_hnb_fwd_bwd_acc`'i `checked=124 → unchecked=124`'e
çevirmesine rağmen native binary **bayt-bayt özdeş** kaldı (md5 aynı). Kök neden
`kor/native.zig`'de:

- `.deref_load`, `.deref_store`, `.field_access`, `.field_store` (≈ satır
  6237-6290) `emitPtrTrapN(...)`'i **koşulsuz** çağırıyordu — `inst.unchecked_access`'e
  bakmıyordu.
- Buna karşılık indexed-mem yolu (`load_mem`/`store_mem`, satır 2228) ve
  `call_read_byte/u32/u64` (7258/9427/9460) `if (!inst.unchecked_access)` ile
  flag'e **uyuyor**; C backend de (`kor/bridge.zig` 1425-1455) uyuyor.

noema fwd yolunun baskın erişimleri struct **field-access** ve pointer
**deref** olduğundan, kanıtlanmış her elision native'de sessizce çöpe gidiyordu.
Her checked erişim = `lea` + 2 `cmp` (global chunk-cache sınırları
`DATA_VADDR+0xC0`/`+0xC8`) + 2 forward `jcc` (cold body out-of-line) ≈ 4-5
instr + 2 branch prediction, **erişim başına, her iterasyonda**.

### 17.4 Bulgu 2 — hiçbir IR pass'i bu op'ları zaten işaretlemiyor

- `dedupAccessChecks`'in `accessCheckKind`'ı yalnız `call_read/write_*`
  builtin'lerini kapsıyor (kor/opt.zig 6169-6173).
- `hoistBoundsChecks`'in `bhAccessWidth`'ı da yalnız `call_read/write_*`
  (6591-6598); ayrıca hoist yalnız **çağrısız, allowlist'li** döngü gövdelerinde
  ateşliyor (`bhLoopOpAllowed` `.call`/`.call_malloc`'ı REDDEDİYOR). fwd hot
  döngüleri alt-kernel çağırdığı için zaten reddediliyor — `HOISTDBG`
  `loops_considered=279 loops_hoisted=4` (%1,4) oranının ana sebebi access-op
  kapsamı değil, gövdedeki çağrılar.

Sonuç: deref/field bounds-check'leri **programın hiçbir yerinde, hiçbir zaman**
elide edilmiyordu.

### 17.5 Tavan (Layer 1 sonrası, solo, rows=32 sentetik, mb_n17)

Layer 1 (§17.6) uygulandıktan sonra UNSAFE vs safe:

| mod | safe | check'siz | kazanç |
| --- | --- | --- | --- |
| mode 1 fwd_whole | 1,709 ms/iter | 1,104 ms/iter | **1,55x** (−%35,4) |
| mode 3 full_step | 8,589 ms/iter | 4,310 ms/iter | **1,99x** (−%49,8) |
| binary boyutu | 594.802 B | 172.914 B | **−%71** |

Yani fwd yolundaki deref/field bounds-check'leri tam adım süresinin ~%35-50'si.
Bu, projenin özgün "eğitim hızını en az 2 kat artır" hedefinin tam karşılığı —
ama **tavan** (tüm check'lerin sound şekilde kaldırılması). Gerçek kazanım,
erişimlerin ne kadarının sound elide edilebildiğine bağlı.

### 17.6 Layer 1 — native flag'e uyar (sevk edildi; zero-risk temel)

`kor/native.zig`'de 4 op (`deref_load/deref_store/field_access/field_store`)
artık `emitPtrTrapN`'i `if (!inst.unchecked_access)` ile çağırıyor (field
op'larında offset≠0 ise trap için gereken `lea` da atlanıyor). Bu, native'i
indexed-mem yolu, `call_read_*` yolu ve C backend ile **tutarlı** hale getiren
bir latent-bug düzeltmesi.

**Zero-risk kanıtı:** production trainer binary'si Layer 1 ile/olmadan
**bayt-özdeş** (md5 `610b9d2084ff901f22a96f22c1dd2da8`), çünkü safe build'de
hiçbir pass bu op'lara `unchecked_access` set etmiyor. Dolayısıyla tüm
production ckpt'ler (96MB `1f53dba8c03fb10c`, budget-200k `cf62f4d542ba0f17`,
full-mod `d139119083852e2e`) trivially bit-exact; suite **231/0**. Layer 1 tek
başına hız vermez — Layer 2'nin ön koşuludur.

### 17.7 Layer 2 — base-başına span guard (kapsamlanan sonraki adım, sevk edilMEDİ)

2x'i kurtarmanın **sound** yolu, codebase'in invariant'ına (kor/ir.zig 22-25:
"`unchecked_access` yalnız runtime `bounds_hoist_guard`'ın doğruladığı yerde set
edilir") sadık kalarak: check'i KALDIRMA, **base başına bir kez** runtime
guard'a indirge.

Tasarı: her **kanıtlanmış-bölge-pointer** base için (param pointer slot'unun
`load_local`'ı · lokal `call_malloc`/`struct_alloc` dest · §16'nın fresh-returning
`.call` dest · bunların copy/phi'si), base'in tanımlandığı (tüm kullanımları
domine eden) noktaya **tek** `bounds_hoist_guard [base, base+struct_size)` koy;
sonra o base'deki tüm `field_access/field_store/deref_load/deref_store`'u
`unchecked_access` işaretle. Guard mevcut, zaten doğrulanmış mekanizma — loop
gövdesi allowlist'inden **bağımsız** olduğundan çağrı içeren fwd döngülerini de
kapsar (hoist'ın kapsayamadığı yer tam olarak burası).

Gerekli iş: (a) base başına struct **boyutu** (sema/type bilgisi), (b) guard'ın
dominan yerleşimi (NonDominatingDef'ten kaçınma — §15'in dominatör dersi),
(c) guard blok yerleşiminin codegen sezgilerini bozmaması (BOUNDS-HOIST
bölümündeki %13 yavaşlama dersi: guard bloğunu header'ın hemen önüne, forward
edge). Risk: soundness-critical, sessiz-kokuşma başarısızlık modu; bit-exact
ckpt'ler yalnız sonucu değiştiren kokuşmayı yakalar → guard şart, saf
provenance-elision YASAK.

### 17.8 Tekrar üretim

```
PATH=/tmp/zigbin:$PATH zig build -Doptimize=ReleaseFast
# Layer1 inert kanıtı: trainer md5'si Layer1 ile/olmadan aynı
# tavan ölçümü (geçici UNSAFE pass gerektirir, §17.2 — repo'da YOK):
#   LIR_UNSAFE_NO_CHECKS=1 ./zig-out/bin/lir build mem_bisect.lir -O2 --backend=native -o /tmp/mb_unsafe
#   safe vs unsafe: mode 1 ~1.55x, mode 3 ~1.99x, binary -%71
# erişim sayımı: LIR_OPTDBG_CHECKS=1 ./zig-out/bin/lir build ... 2>&1 | grep CHKDBG
# hoist özeti:   LIR_OPTDBG_HOIST=1 ... 2>&1 | grep HOISTDBG
```

## Bölüm 18 — Layer 2 denemesi: base-başına span guard neden production'da sound değil (2026-12-03)

§17.7'nin kapsamladığı Layer 2 (proven base başına tek `bounds_hoist_guard`,
sonra o base'deki field/deref probe'larını elide et) **denendi, ölçüldü ve
production için sound bulunmadı.** Bu bölüm negatif sonucu ve tam olarak neden
başarısız olduğunu kaydeder — ki tekrar denenmesin.

### 18.1 İlk deneme: parametre base'leri (SOUND DEĞİL — false-trap)

İlk sürüm "proven base" olarak **parametre pointer'larını** aldı (param_ptr
slot'unun `load_local`'ı): bir struct/pointer param'nin tüm çağrı boyunca geçerli
bir bölge pointer'ı olduğu varsayıldı, guard param load'un hemen sonrasına
kondu. mem_bisect'te 119 guard / 707 elision üretti, binary −%18, fwd_whole
**1.15x** hızlandı — ama **`mode 3`/`mode 4` (apply_grads yolu) SIGILL (ud2)
ile çöktü.**

Bisect (fi bazında atlama) suçluyu `nv3_trainer_apply_grads_tele`'ye indirdi.
İmza: `(tr: Nv3EkHnbTrainer, lr: f64, max_grad_norm: f64, tele: *f64)`. İki
guard konmuştu: `tr` (slot 1, maxoff=136) ve **`tele` (slot 4, maxoff=8)**.
Kaynakta `tele` bir **raw `*f64` pointer** ve **koşullu** dereference ediliyor:

```
if tele != (0 as *f64) { tele[0]=0.0; tele[1]=1.0; ... }
```

İki ölümcül kusur:
1. **Koşulsuz guard vs koşullu erişim.** Per-access probe yalnız erişim
   koşunca (yani `tele != 0` içinde) çalışır. Guard'ı param load'da
   **koşulsuz** koydum → `tele` NULL geçtiğinde (mode 4 sentetik çağrısı)
   guard `[0, 8)` aralığını doğrulamaya çalışıp trap ediyor.
2. **Raw pointer'dda dinamik boyut.** `tele[i]` sabit-indeks erişimleri
   `field_store(tele, i*8)`'e düşüyor — struct field'dan **ayırt edilemez**.
   `maxoff` fonksiyondaki statik maksimum ofset; runtime'da `tele` daha küçük
   bir buffer'a işaret edebilir (veya yüksek ofsetli erişimler bir uzunluk
   param'sinin arkasında koşullu olabilir). Statik maxoff ile span guard,
   per-access check'in kabul edeceğini reddediyor.

`tr` (struct param, sabit tip boyu, asla NULL değil) sound'du; ama IR'de
`param_ptr_mask` yalnız "pointer-like" diyor, **struct vs raw-pointer
ayırmıyor** — ikisi de aynı şekilde field op'larla erişiliyor. Güvenli olanı
güvensizden ayıracak bilgi IR'de yok.

### 18.2 Sound pivot: yalnız lokal taze struct alloc'lar (sound ama KAZANÇ YOK)

Param base'ler tamamen bırakıldı; base kümesi **yalnız `call_malloc`+`struct_alloc`
dest'leri** (lokal taze struct literal'ler) ile sınırlandı. Bunlar tanımlarında
**koşulsuz geçerli**: non-null, tek allocation = tek chunk, sabit boy; guard
asla false-trap etmez ve `maxoff ≤ struct_size`. Koşullu erişim sorunu da yok
(taze alloc her zaman geçerli). Ayrıca `call_free`'ye giden veya çok-def'li
vreg'ler dışlandı.

Sonuç (mb_n17): **48 guard / 461 elision**, binary −%12, ve **tüm modlar
EXIT=0** (crash gitti). Ama **fwd hot path'ine hiç dokunmuyor**:

| fonksiyon | checked | unchecked |
| --- | --- | --- |
| nv3_ek_hnb_fwd_bwd_acc | 103 | 21 |
| nv3_ek_hnb_top_fwd_bwd | 89 | **0** |
| nv3_ek_hnb_level_run | 83 | **0** |
| nv3_ek_hnb_embed_conv_fwd / _bwd | 31 / 44 | **0 / 0** |
| nv3_ek_hnb_rev_seq_fwd_bwd | 52 | **0** |
| nv3_trainer_apply_grads_tele | 138 | **0** |

Timing: **fwd_whole 0.988x (−%1,2), full_step 0.992x (−%0,8)** — yani guard
call overhead'i, hot path'te kaldırılan check olmadığı için **hafif
pessimizasyon**. 461 elision soğuk fonksiyonlarda (main, save/load, generate);
fwd kernel'lerinin field erişimleri **param base'lerde** (`m`, `batch`, `tr`),
lokal struct literal'de değil.

### 18.3 Neden dedup de kurtarmaz

`dedupAccessChecks` (adres başına bir check) field/deref'lere genişletilse bile
fwd'de işe yaramaz: anchor'ları **her store ve her call**'da sıfırlıyor
(`if (ak.is_store) an_n=0`; `!isCheckTransparentOp → an_n=0`), fwd kernel'leri
ise store + alt-kernel çağrısıyla yoğun — iki aynı-adres check arasında anchor
hayatta kalmıyor. Ayrıca aynı base'in farklı ofsetleri farklı adresler; span
kanıtı olmadan dedup edilemez.

### 18.4 Sonuç ve sound gelecek yolu

**Production fwd yolundaki bounds-check maliyeti (~%35-50, §17.5 tavanı) mevcut
IR bilgisiyle sound şekilde kaldırılamaz.** Erişimler parametre base'lerde;
param'ler NULL/koşullu/dinamik-boyutlu olabiliyor; per-access check'ler
koşullu, tek dominatör guard koşulsuz. Layer 1 (§17.6, native flag'e uyuyor)
doğru ve inert kalıyor — sound bir Layer 2'nin ön koşulu olarak commit'li.

**2x'i sound yakalamanın tek yolu:** sema'nın bilinen **parametre tip
bilgisini IR'ye taşımak** — `param_ptr_mask`'a ek bir "struct-typed param"
maskesi (raw-pointer'dan ayırt). Struct param'ler (ör. `m: Nv3EkHnbModel`,
`tr: Nv3EkHnbTrainer`) her zaman geçerli, sabit boy, NULL değil → span guard
sound. Raw-pointer param'ler (`tele: *f64`) checked kalmalı. Bu, sema → IRGen →
`IRFn` → opt geçişi gerektiren çok-dosyalı bir değişiklik; kendi başına,
ayrıca doğrulanması gereken bir iş. Bu bölümde denenen kestirme (param tip
bilgisi olmadan param base'leri guard'lamak) **ölçüldü ve reddedildi**.

### 18.5 Tekrar üretim (deneme; repo'da YOK — §18.1/18.2 kodu revert edildi)

```
# guard ekleme + elision, fi-bazında bisect, NOELIDE/PROVENDBG kapıları geçiciydi.
# Tree şu an 66badda (Layer 1 only); Layer 2 kodu commit edilmedi.
# sound pivot ölçümü: LIR_OPTDBG_PROVEN=1 ... 2>&1 | grep PROVENDBG  -> 48/461
# fwd_whole 0.988x, full_step 0.992x (pessimizasyon) -> sevk edilmedi
```

## Bölüm 19 — Layer 2 SOUND yolu: struct-value parametre span guard'ı (2026-12-04)

§18 Layer 2'yi parametre base'leri için sound bulmamıştı (raw-pointer `tele: *f64`
NULL/koşullu → false-trap SIGILL) ve lokal-alloc subset hot path'e değmiyordu.
§18.4'ün işaret ettiği sound yol uygulandı ve **production'da ölçüldü, doğrulandı,
sevkedildi.**

### 19.1 Anahtar: sema struct-value param'yi raw-pointer'dan zaten ayırıyor

`SemaType` (sema.zig) `.struct_t` (struct **değer** param: `tr: Nv3EkHnbTrainer`,
`m: Nv3EkHnbModel`, `batch: Nv3EkHnbBatch`) ile `.ptr`/`.ptr_float`/`.ptr_byte`
(**raw pointer**: `tele: *f64`) varyantlarını ayırıyor. §18'in hatası ikisini de
"pointer-like" sayıp (`param_ptr_mask`) aynı tutmaktı. Çözüm: sema'nın bu
ayrımını IR'ye taşımak.

- **`IRFn.param_struct_mask: u8`** (kor/ir.zig): bit pi yalnız param pi `.struct_t`
  ise set. sema bilgisi yokken **0** (muhafazakâr: hiç guard emit etme).
- **ir_gen.zig**: param döngüsünde `si.node_types[p] == .struct_t` ise
  `struct_mask |= 1<<pi`; `param_ptr_mask`'a paralel kurulur.

### 19.2 Neden struct-value param sound, raw pointer değil

Bir `.struct_t` param bir struct **değeridir**: çağıran gerçek, **non-null**,
**sabit boy**lu bir allocation geçirir ve allocator **tek bir allocation'ı asla
chunk'lar arasına bölmez** → `[base, base+struct_size)` tek chunk içindedir.
`maxoff` (fonksiyonun uyguladığı en büyük sabit field extent) ≤ struct_size
olduğundan `[base, base+maxoff)` de tek chunk'ta. Guard tam olarak her
per-access probe'un doğruladığını (aralığın bölge üyeliği) **bir kez** doğrular.

Raw pointer (`.ptr_float` `tele`) NULL olabilir, **koşullu** dereference edilir
(`if tele != 0`), ve runtime uzunluğu statik maxoff'un altında olabilir → guard
false-trap eder (§18.1). Bunlar mask'e girmez, per-access check'lerini korur.

**Güvenlik özelliği:** guard bir RUNTIME check'tir; span tek chunk'ta değilse
**trap eder (gürültülü SIGILL), sessiz bellek-kokuşması DEĞİL.** Elide edilen
erişimler yalnız guard **geçtikten sonra** elidedir. Yani yanlışlık ancak
görünür bir crash olarak ortaya çıkar — validation'da yakalanır.

### 19.3 `elideStructParamChecks` (kor/opt.zig)

`freeProvenLocalStructs`'tan sonra, O2'de koşar. Her fonksiyonda:
1. struct-param slot'larını topla (`param_struct_mask` ∧ `param_slots`).
2. base = o slot'un **tek-def** `load_local` dest'i (`call_free`'ye giden veya
   çok-def'li vreg'ler elenir).
3. her base için `maxoff` = erişilen en büyük `field_offset+8` (deref için 8).
4. base'in def'inden **hemen sonra** tek `bounds_hoist_guard(base, maxoff)` yerleştir
   (def tüm kullanımları domine eder → guard tüm elide erişimleri domine eder;
   blok içinde ters-indeks sırayla eklenir ki kaymalar pozisyonları bozmasın).
5. guard alan base'lerdeki tüm `field_access/field_store/deref_load/deref_store`
   → `unchecked_access=true` (Layer 1 ile native artık bu flag'e uyuyor).

Guard çağrı başına **bir kez**, field erişimleri döngü içinde **her iterasyon**
koşar → guard fazlasıyla amortize edilir. `bounds_hoist_guard` ayrıca
`isCallClobberingOp`'a eklendi (kor/native.zig): guard bir `__lir_chk_ptr_n`
çağrısı olduğundan SSE dosyasını clobber'lar; bu, codegen'in `fpCacheDropAll`'ı
ile allocator'ın `vreg_crosses_call`'ını (aynı predicate'i paylaşır) inline
guard'lar için tutarlı kılar.

### 19.4 Ölçümler (solo, 2-core Xeon 2.60GHz, Zig 0.13, ReleaseFast)

| gate | base (66badda) | Layer 2 (struct-param) | Δ |
| --- | --- | --- | --- |
| mem_bisect guard/elision | — | 110 guard / 695 elision | fwd kernel'leri: apply_grads_tele 90/48 · top_fwd_bwd 49/40 · level_run 50/33 · embed_conv 15/16+24/20 · fwd_bwd_acc 96/28 · rev_seq 38/14 |
| mb binary boyutu | 594.802 B | 488.306 B | −%18 |
| mb mode 1 fwd_whole | 1,669 ms/iter | 1,496 ms/iter | **1.116x (+%10,4)** |
| budget-200k (8 MB) | 73,0 / 72,4 s | 67,2 / 67,4 s | **−%7,4**; CKPT `cf62f4d542ba0f17` **bit-bit aynı** |
| **96 MB bounded (production)** | 384,6 s | **352,7 s** | **−%8,3**; CKPT `1f53dba8c03fb10c` **bit-bit aynı**, RSS 626,0 MB, deep_bad_shards=0 |
| 8 MB full-mod (production) | n17 3384,8 s · orijinal ref 5113,5 s | **2922,3 s** · RSS ~210 MB plato · EXIT 0 | **−%13,7** (n17'ye göre; §16+§19 birlikte) · orijinal refe göre −%42,8; CKPT `d139119083852e2e` **bit-bit aynı** |
| suite | 231/0 | **231/0** | native+vm+c, LIR_TEST_JOBS=1, solo — **hiçbir struct param false-trap etmedi** |
| mem_bisect modları | 1-14 OK (15 önceden bozuk) | **1-14 OK** | mode 15 (linear_forward) baseline'da da SIGILL — önceden var olan harness OOB'u, bu işle ilgisiz |

Kümülatif production (96 MB bounded): v12 396,0 s → §16 383,5 s → **§19 352,7 s**
(orijinal 405,5 s'e göre **−%13,0**).

### 19.5 Kapsam ve sınırlar (dürüstlük)

- Bu **sound subset**'tir: yalnız struct-**value** param'ler. `ptr_struct`
  (struct'a pointer), lokal struct alloc'lar (§18.2'de hot path'e değmiyordu),
  ve raw pointer'lar bilinçli olarak dışarıda — hepsi per-access check'lerini
  koruyor. §17.5'in 1.55-2x **tavanı** sound değil (tüm check'leri kaldırmayı
  gerektiriyordu); yakalanan gerçek kazanç 96 MB'da **−%8,3**.
- `ptr_struct` param'ler (ör. bir struct'a işaret eden ama değer-semantikli
  olmayan) gelecekte, NULL-olmama kanıtıyla, eklenebilir — ayrı, doğrulanması
  gereken bir iş.

### 19.6 Tekrar üretim

```
PATH=/tmp/zigbin:$PATH zig build -Doptimize=ReleaseFast
./zig-out/bin/lir build ai/noema_v3_upload_trainer.lir -O2 --backend=native -o /tmp/ut_SP
./zig-out/bin/lir build ai/noema_v3/perf/mem_bisect.lir   -O2 --backend=native -o /tmp/mb_SP
# guard dökümü: LIR_OPTDBG_PROVEN=1 LIR_OPTDBG_CHECKS=1 ./zig-out/bin/lir build ... 2>&1 | grep -E "PROVENDBG|SGUARD|CHKDBG"
# suite:        LIR_TEST_JOBS=1 python3 ai/run_tests.py        (231/0)
# budget-200k:  python3 /tmp/run_ab.py /tmp/ut_SP /tmp/abSP /tmp/p8full/corpus8.tr.txt 200000
# 96 MB:        python3 ai/noema_v3/perf/run96.py /tmp/ut_SP /tmp/r96SP
# full-mod:     python3 /tmp/run_full_mon.py /tmp/ut_SP /tmp/fullSP /tmp/p8full/corpus8.tr.txt
# corpus:       python3 ai/noema_v3/build_pretrain_corpus_at_scale.py --pool-file \
#                 ai/noema_v3/pretrain_pool_snapshot.txt --out <yol> --target-bytes 8000000|96000000
```
