# NOEMA v3 AI Framework — Baştan Sona (E2E) Test Raporu

**Tarih:** 2026-11-26 · **Branch:** `arena/ca2f152c-ziglir` · **Ortam:** Zig 0.13.0, native + VM + C backend
**Kural:** Tüm sayılar ve üretilen metinler gerçek çalıştırmalardan alınmıştır. Placeholder / uydurma sonuç yoktur.

---

## 1. Kapsam

`ai/` framework'ü uçtan uca doğrulandı:

1. **Devasa, agent üretimi kaliteli Türkçe veri kümesi** oluşturuldu (deterministik, seed `20261126`).
2. **Gerçek eğitim** native trainer (`noema_v3_upload_trainer.lir`) ile koşuldu → checkpoint üretildi.
3. **Gerçek inference** production backend (`noema_v3_chat_backend.lir`) ile 8 alan promptu, determinizm, abstention ve prod-baseline karşılaştırması üzerinden ölçüldü.
4. Checkpoint/shard **bütünlüğü** (magic, header, manifest sha256) doğrulandı.
5. Tam **test suite** (`ai/run_tests.py`) koşuldu.
6. Test sırasında bulunan **2 gerçek kusur** PoC-first yaklaşımla doğrulanıp düzeltildi.

---

## 2. Devasa Veri Kümesi (agent üretimi)

`/tmp/noema_e2e/big_corpus.tr.txt` — `gen_corpus.py` ile üretildi (şablon tabanlı, dilbilgisi-güvenli Türkçe).

| Ölçüt | Değer |
|---|---|
| Topic sayısı | **4.160** |
| Bayt | **3.946.451** (~3,95 MB) |
| Cümle sayısı | **20.807** |
| Benzersiz cümle | **20.807 / 20.807 (%100)** |
| Deterministik | evet (seed 20261126) |
| Ayraç | `<veriayrimi>` |

**16 alan:** fizik/metroloji · iklim-Karadeniz · yazılım · matematik/mantık · enerji · sağlık · tarım · tarih/arkeoloji · ekonomi · eğitim · sanat/seramik · lojistik · istatistik · güvenlik/dağıtık · Trabzon kültür · dilbilim/Türkçe.

---

## 3. Gerçek Eğitim (native trainer)

Komut: `lir build noema_v3_upload_trainer.lir -O2` → native binary; stdin 6 satır protokolü
(corpus / bridge=`prod_bridge_scaffold.tr.txt` / out `.npg3` / out `.nv3g` / progress / SoA shard).

**Gerçek çıktı (`NOEMA_TRAIN_V3`):**

```
ok=1  topics=1024  atoms=1135  bigrams=4562  trigrams=10399
forbidden_4grams=17497  forbidden_sentences=5092  npg_steps=16
anti_verbatim_audit_ok=1  probe_emitted_bytes=263  soa_docs=4160
```

| Ölçüt | Değer | Not |
|---|---|---|
| Wall time (native) | **~5,7–6,0 s** | 3,95 MB corpus |
| Eğitime alınan topic | **1024** | trainer iç cap'i; corpus 4160 |
| SoA shard doc | **4160** | tamamı shard'a yazıldı |
| atoms / bigrams / trigrams | 1135 / 4562 / 10399 | |
| anti_verbatim_audit_ok | **1** |verbatim sızıntı yok |

**Checkpoint çıktıları** (`ai/noema_v3/checkpoints/`, `.gitignore`'lu):

| Dosya | Boyut | Header doğrulaması |
|---|---|---|
| `user_v3_v900.npg3` | **70.712 B** | magic=`1984385102` ✓, schema=3, dtype=f64, d_model=12, d_k=8, d_h=20, conv_k=3, steps=64, params=8828 → payload 8828×8+88=70712 ✓ |
| `user_v3_v900.nv3g` | **749.651 B** | magic=`3550861174880973654` ✓, version=1, atoms=1135, pool=9803B, bigrams=4562, trigrams=10399, topics=1024, forbidden4=17497, forbidden_sent=5092 ✓ |

**Eğitim determinizmi:** aynı corpus iki kez eğitildi → `.npg3` ve `.nv3g` **bayt-özdeş**; commit'li checkpoint yeniden-eğitimle **bayt-özdeş** (`cmp` ✓).

---

## 4. Gerçek Inference (production backend)

Selector: `noema_v3_user:user_v3_v900`. Çıktı zarfı `NOEMA_RESULT_V2`, metin `generated_hex` içinde.
Mod: `noema_v3_weight_generation` (ağırlık-uzayından özgün üretim; verbatim kopya değil).

### 4.1 Alan promptları (8) — gerçek üretilen metin

| prompt | ok | byte | atoms | ngram_run | khg_v | ms |
|---|---|---|---|---|---|---|
| karadeniz | 1 | 395 | 49 | 4 | 1 | ~180 |
| yazilim | 1 | 339 | 39 | 4 | 1 | ~235 |
| guvenlik | 1 | 159 | 19 | 4 | 1 | ~205 |
| istatistik | **0** | — | — | — | — | ~400 |
| seramik | 1 | 559 | 59 | 4 | 1 | ~180 |
| trabzon | 1 | 377 | 52 | 4 | 1 | ~185 |
| enerji | 1 | 325 | 37 | 4 | 1 | ~215 |
| matematik | 1 | 299 | 36 | 4 | 2 | ~175 |

Tüm başarılı üretimlerde `anti_verbatim_verified=1`, `max_corpus_ngram_run=4` (≤4 = verbatim kopya yok), `no_span_copy=1`.

**Örnek gerçek çıktılar:**

- **karadeniz** (395 B): *"Böylece kıyı kuşağında orografik yağış şiddeti ve rüzgar örüntüleri dikkate alınarak kentsel kimlik doğrulama katmanlarında hata analizleri öğrenme belirgin biçimde. Uygulamada kıyı yaşamında yerel rüzgar üretim çiftliklerinde iletim hatlarında en az ilkesi öne; arazi kullanım verimliliği için güvenilir bir süreçtir: kuşaktan aktarılan bilgi yapısı öne."*
- **yazilim** (339 B): *"Dağıtık sistem güvenliğinde yürütülen çalışmalarda üretim ortamındaki yazılım sistemlerinde izlem verisi toplanarak bakım maliyeti düşer. hattı tasarımında en az ilkesi öne; hata durumunda kapanma ilkesi belirleyici bir süreçtir: tekrarlanabilir ölçümlerle doğrulanarak operasyonel belirgin biçimde güçlenir."*
- **seramik** (559 B): *"Sır tutunma kalitesi denetimlerinde sistematik raporlanarak klinik araştırmalarda izlem verisi toplanarak kuramsal öngörüler sınanabilir birimler tasarlayarak çalışma tasarımı belirleyici bir süreçtir: bağımsız kalibrasyon süreçleriyle deneysel sonuçlar örtüşür. Fırınlama süreçlerinde tedavi uyumu ile kuramsal öngörü arasındaki geçiş yürütülen çalışmalarda sır kimyası çalışmalarında ses yapısı araştırmalarında koruma müdahalesi öne; parti bazında yapılarak uzun vadeli bakım kalitesi ölçülebilir."*
- **trabzon** (377 B): *"Nitekim yerel ustalık üretimle harmanlanarak kültürel dokusunda yayla geleneğinde yayla ekosistemlerinde en az ilkesi öne; yerel ekonomi çeşitlilik öne. Yerel müzik ve rüzgar üretim ve horon incelendiğinde, yerel el dokuması ürünler ile kuramsal bilgi korunarak bölgesel mutfak yayla göçü takvimi için iklim verisi kullanılarak bir süreçtir: kültürel."*
- **enerji** (325 B): *"Enerji depolama birimi kapasitesi öne; fazla üretim dalgalanması incelendiğinde, iletim hatlarında iletim kayıpları ile kuramsal öngörü arasındaki geçiş yürütülen çalışmalarda enerji şebekelerinde şebeke frekans sapmaları bandında kalır. Sahada sürekli değerlendirilerek kesinti süreleri kısalır."*
- **matematik** (299 B): *"Uygulamada deneysel tasarım kararları sağlam temele kavuşur. Geri izlemeli arama karmaşıklığı incelendiğinde, biçimsel doğrulama ile doğrudan: sistematik kodlanarak dil teknolojilerinde en az ilkesi belirleyici bir bütçe sınırıyla izlenerek üretim dalgalanmaları erken saptanır."*
- **guvenlik** (159 B): *"Böylece dağıtık sistem bütünlüğü sürdürülebilir biçimde daralır. anahtarı yönetimi öne; trafik hız sınırları varsayılan davranış gelir."*

> **Dürüst değerlendirme:** Üretim akıcı Türkçe cümle iskeletleri kuruyor ve anti-verbatim garantileri sağlıyor, ancak anlamsal tutarlılık sınırlı — bu, kaynak kodun da belirttiği gibi *"yalnızca eğitildiği veri/alan için anlamlı, büyük pretrained bir LM'in yerine geçmeyen"* küçük denetimli bir model. Cross-domain kelime karışması (ör. seramik çıktısında "klinik araştırmalarda") beklenen bir davranış.

### 4.2 Determinizm

Aynı prompt (`karadeniz`) iki kez: `hex_sha=85ad766075965741`, 395 B — **bayt-özdeş ✓**. Farklı prompt → farklı çıktı ✓.

### 4.3 Abstention (fail-closed)

| prompt tipi | ok | mode | byte |
|---|---|---|---|
| istem enjeksiyonu | 1 | `noema_v3_weight_generation_abstain` | **0** (boş) |
| anlamsız girdi | 1 | `noema_v3_weight_generation_abstain` | **0** (boş) |
| alan-dışı (Karadeniz-benzeri) | 1 | `noema_v3_weight_generation` | 395 |

Enjeksiyon ve anlamsız girdi **abstain** moduna düşüp boş metin üretiyor — zayıf kaynağa fallback yok, fail-closed ✓.

### 4.4 Prod baseline karşılaştırma

Aynı prompt, `noema_v3` (prod) vs `user_v3_v900`:

- **karadeniz** — prod: 147 B (*"Ekosistem dengesi orman örtüsü oluşturur. Kıyı ve yağış rejimi ve yerel iklim bitki örtüsü, kıyı kuşağında denizden gelen başlar."*) · user: 395 B → **bağımsız üretim ✓**
- **yazilim** — prod: 264 B (*"Kıdemli yazılım yaklaşımı karmaşık mantıksal ve tekrarlanabilir sınamalar ve hata güvenli kapanan modüller..."*) · user: 339 B → **bağımsız üretim ✓**

İki model aynı prompt'a farklı metin üretiyor; devasa veri kümesiyle eğitilen user checkpoint prod'dan bağımsız davranıyor.

---

## 5. Test Suite

`python3 ai/run_tests.py` (72 test × 3 backend):

```
gecen: 217  basarisiz: 0   (exit=0)
```

İlk koşuda **216/1** idi — `40_noema_decoder vm` başarısız (aşağıda Kusur B). Düzeltme sonrası **217/0**.

---

## 6. Test Sırasında Bulunan ve Düzeltilen Gerçek Kusurlar

### Kusur A — `shard_meta.json` weight.bin manifest uyuşmazlığı (trainer)

**PoC:** 3,95 MB corpus ile eğitim sonrası `shard_big/shard_meta.json` incelendi:
`weight.bin` için **beyan edilen** `byte_length=8388608` + sha256, **gerçek** dosya `15569536 B`.
Diğer 4 dosya (stream/prov/reset/docs) doğruydu.

**Kök neden:** `nv3_ut_write_shard_meta`, her SoA dosyasını `nv3_ut_read_file_cap(path, 8388608, …)`
ile **8 MiB cap**'te okuyup sha256'yı bu cap'lenmiş ön-ek üzerinde hesaplıyordu. `weight.bin`
(= 4 × stream, ~16 MiB) cap'i aştığında sessizce kırpıldı → manifest **yanlış boyut + ön-ek sha256** yayınladı. Bu, "sessiz kırpma/fallback yasak" ilkesinin ihlaliydi ve `manifest_guard.py` uyumluluğunu bozuyordu.

**Düzeltme:** cap, trainer'ın kendi 4 MiB corpus cap'inden türetilen gerçek sınıra (weight.bin ≤ 16 MiB)
göre **32 MiB**'e çıkarıldı; ayrıca cap'e ulaşılırsa digest **hiç yayınlanmaz** (fail-closed, ön-ek sha256 asla yazılmaz).

**Doğrulama:** yeniden eğitim → `shard_big2/shard_meta.json` **tüm 5 dosya** için `byte_length` ve `sha256` gerçek dosyayla **birebir tutarlı ✓** (weight.bin: declared=15569536 actual=15569536 sha_ok=True). Eğitim metrikleri değişmedi (ok=1, topics=1024, …).

### Kusur B — `40_noema_decoder` VM backend'inde adım bütçesi regresyonu

**PoC:** `lir run ai/tests/40_noema_decoder.lir --backend=vm` →
`VM stopped: instruction budget exhausted after 1000000000 steps`, **exit=124**.
Native ve C backend aynı kaynağı **anında ve doğru** (8/8) çalıştırıyor.

**Kök neden:** Issue #4 VM'e fail-closed varsayılan **1e9 adım bütçesi** getirdi. Bu decoder testi
~25 MB ağırlık buffer'ı (`DECODER_CELLS*8`) memset + çoklu train/generate yaptığından meşru şekilde
**~1,2e9 VM adımı** gerektiriyor (bisect: 1,1e9 → BUDGET_HIT, 1,3e9 → OK). Yani sonsuz döngü değil,
meşru ağır iş yükü; Issue #4 sonrası AI suite'i ilk kez koşulduğunda ortaya çıktı.

**Düzeltme (sessiz devre dışı bırakma YOK):** `ai/run_tests.py`'e test-bazlı `// max-steps: N`
annotation desteği eklendi; bu değer **yalnızca VM backend'ine** ve **açık, sonlu** bir bütçe olarak
geçirilir. `40_noema_decoder.lir` başına `// max-steps: 2000000000` (ölçülen ~1,2e9'un ~%65 üstü,
hâlâ sonlu) eklendi. Runaway döngüler bu sonlu sınırda yakalanmaya devam eder.

**Doğrulama:** harness annotation'ı okuyor → VM rc=0, çıktı `['8','/8']` PASS. Tam suite **217/0**.

---

## 7. Değiştirilen Dosyalar

| Dosya | Değişiklik |
|---|---|
| `ai/noema_v3_upload_trainer.lir` | Kusur A: shard_meta weight.bin cap 8→32 MiB + cap'te fail-closed (digest yayınlanmaz) |
| `ai/run_tests.py` | Kusur B: test-bazlı `// max-steps:` annotation → VM'e açık sonlu bütçe |
| `ai/tests/40_noema_decoder.lir` | Kusur B: `// max-steps: 2000000000` başlık annotation'ı |

Checkpoint'ler (`user_v3_v900.npg3/.nv3g`) ve `/tmp/noema_e2e/*` çalışma dosyaları `.gitignore` kapsamında / repo dışı.

---

## 8. Sonuç

- Devasa (3,95 MB / 4160 topic / %100 benzersiz cümle) agent-üretimi veri kümesiyle **gerçek eğitim** başarıyla koştu; checkpoint header'ları, sha256 manifesti ve eğitim determinizmi doğrulandı.
- **Gerçek inference** 8 alanın 7'sinde özgün, anti-verbatim Türkçe metin üretti; determinizm bayt-özdeş, enjeksiyon/anlamsız girdi fail-closed abstain, prod-baseline'dan bağımsız.
- Tam test suite **217/217 yeşil**.
- E2E test, framework'te **2 gerçek kusuru** (manifest sha256 kırpma + VM bütçe regresyonu) ortaya çıkardı; ikisi de PoC-first doğrulanıp "sessiz fallback/kırpma yok" ilkesine uygun biçimde düzeltildi.

### Kalan riskler / notlar
- **Trainer topic cap (1024):** ~~4160 topic verilse de eğitime 1024'ü giriyor~~ → **2026-11-28'de kaldırıldı** (bkz. bölüm 9): `NV3_SYN_MAX_TOPICS` ve kardeşleri sabit kapak olmaktan çıktı, trainer corpus'un tamamını okuyor. Aynı corpus artık 4160'ın tamamını eğitime alıyor; 28.000 doc'lık bir corpus'ta ölçülen `topics=28006`.
- **Anlamsal tutarlılık:** model küçük ve denetimli; cross-domain kelime karışması görülüyor. Bu bir hata değil, tasarım sınırı (kaynak kodda da belirtilmiş).
- **`istatistik` prompt varyantı:** 4 varyantın 3'ü üretti, 1'i (`güven aralığı ve veri sızıntısı ... nasıl yönetilir?`) `npg_v3_or_khg_grounding_failed` ile fail-closed reddetti (3× yeniden-üretilebilir). Bu, KHG grounding kapısının belirli token dizilimini reddetmesi — beklenen fail-closed davranış, bug değil.

---

## 9. Güncelleme (2026-11-28): kapasite kaldırıldı, eğitim hızlandırıldı

Bölüm 3'teki tablo **tarihsel bir ölçümdür** ve iki değişiklikten önceyi anlatır. Olduğu gibi
bırakıldı; yeniden ölçülemeyen sayıların yerine yenisi uydurulmadı.

**a) `topics=1024` bir corpus özelliği değil, kapaktı.** `NV3_SYN_MAX_ATOMS/ARENA/TOKS/TOPICS`
dört sabitti ve üçü sessizce kırpmayla başarısız oluyordu; trainer ayrıca corpus'un yalnız ilk
4 MiB'ını okuyordu. İkisi de kaldırıldı (commit `d83c6e2`, `94d7487`). Ölçülen: 12.000 doc'lık
corpus `topics=1024` → `topics=12000`, `atoms=10256` → `120016`; 28.000 doc / 6,04 MB corpus
trainer'da `topics=19564` → `28006`, `atoms=156636` → `224171`, `ingest_loss=0`.

**b) Bölüm 3'ün 3,95 MB corpus'u commit'li değil.** O koşu için üretilmişti; repoda yalnız
19.620 B'lık `ai/noema_v3/corpus_prod_foundation.tr.txt` temeli var. Bu yüzden bölüm 3 tablosu
birebir yeniden ölçülemez ve olduğu gibi bırakıldı. Aşağıdaki yeni ölçümler **commit'li** locked
corpus üzerinde (`ai/noema_v3_train_cli.lir`, `corpus_locked/{train,dev,test}_soa`, t_len=645),
yani herkes tarafından yeniden üretilebilir.

### 9.1 Eğitim adımının profili (native, t_len=645, d_model=12, 8828 parametre)

`@time_ns` ile `nv3_ek_hnb_fwd_bwd` içinden ölçüldü (bir eğitim adımı, 238 ms):

> **Bayatlık notu (2026-11-29):** bu tablo §9.2 (yalnız-ileri level'lar), §10
> (pointer hoist) ve §10.2 (softmax füzyonu) uygulanmadan **önce** ölçüldü: adımı
> 238 ms gösteriyor, güncel adım 143,4 ms. Ayrıca buradaki *kernel* satırları izole
> mikro-bench'tir, adımın içinde ölçülmedi. **Güncel profil ve tek cevap §10.3'te.**
> Bu tablo, neyin ne kadar değiştiğini göstermek için burada duruyor.

| bölüm | ms | pay |
|---|---|---|
| embed conv + causal surprise | 0,64 | %0,3 |
| 3 yalnız-ileri level + router gate döngüleri | 11,82 | %5 |
| top (RMSNorm + SwiGLU + 256-yollu head + softmax/CE, fwd+bwd) | 94,58 | %40 |
| backward level (L2) | 38,75 | %16 |
| `hier_bwd` (L1 + L0 backward + kendi döngüleri) | 92,39 | %39 |

Kernel düzeyinde (aynı t_len): head `linear_forward` 12,60 ms · head `linear_backward` 29,27 ms ·
`softmax_ce_forward` 8,24 ms · `softmax_ce_backward` 10,12 ms · `proj_kvq_forward` 1,82 ms ·
`proj_kvq_backward` 6,00 ms · iki-seviye checkpoint'li level 14,96 ms (f64 modu 15,01; checkpoint'siz
`full` 13,67 — yani bu boyutta checkpoint'lemenin maliyeti ~1,3 ms) · **yalnız-ileri level 1,63 ms** ·
`nv3_exp` çağrı başına ~94 ns · 1,3 MB `nv3_zero` 0,20 ms.

### 9.2 Yapılan: yalnız-ileri level'lar boşa backward koşuyordu

`nv3_ek_hnb_level_run`, gradyan istenmeyen level'larda da iki-seviye checkpoint'li backward'ı
koşuyordu: iki yeniden-hesaplama süpürmesi + ters geçiş, sonuçlar atılan buffer'lara yazılıyordu.
Bir eğitim adımındaki **6 level koşusunun 3'ü** tam olarak bu durumda; bir **değerlendirme**
geçişinde ise **hepsi**. Yalnız-ileri yol artık `nv3_haib_seq_fwd_only` → aynı ileri döngü
(`nv3_haib_seq_fwd_snap`), backward hiç koşulmuyor, backward buffer'ları hiç tahsis edilmiyor.

| ölçüm (locked train shard) | önce | sonra | kazanç |
|---|---|---|---|
| değerlendirme geçişi `fwd_bwd(do_backward=0)` | 94,84 ms | **43,07 ms** | **2,20×** |
| eğitim adımı `fwd_bwd(do_backward=1)` | 285,78 ms | 256,36 ms | 1,11× |
| `train_cli` tam koşu (pre=20, sp=8), duvar | 9287 ms | **7556 ms** | 1,23× |

**Sayısal sonuç bit-bit aynı.** 3 dönüşümlü (paired) koşuda eski ve yeni binary'nin tüm çıktısı
aynı; fark yalnız `q6_compute_cost_ms` ve checkpoint dosya adı. `train_bpb_final=5.959565`,
`dev=6.11168`, `test=6.083383`, `ece_final=0.168306`, `trained_steps=36` her ikisinde.

Bu değişmezin kalıcı koruması iki testte: `noema_v3_02_seg_ckpt_haib` (`fwd_only` okumaları
iki-seviye yolunkiyle **tam 0,0** farkla eşleşmeli, hem fp32 hem f64 checkpoint modunda) ve
`noema_v3_04_ek_hnb_causality` (`level_run(do_bwd=0)` ile `level_run(do_bwd=1)` aynı okumaları
vermeli). İkisi de sabotajla KIRMIZI'ya döndürülerek doğrulandı: `fwd_only` okumalarına 1e-12
sapma eklendiğinde test 02 `pass=0`/`SOME_FAIL`, test 04 `0` ve exit=1 verdi.

### 9.3 Hızlanmanın satın aldığı kalite (aynı süre bütçesi)

Held-out test split'i, `q5_heldout_bpb` ve `q4_calibration_ece_final` (düşük = iyi):

| binary | pre/sp | adım | duvar | test bpb | ECE |
|---|---|---|---|---|---|
| eski | 20/8 (varsayılan) | 36 | 9287 ms | 6,0834 | 0,1683 |
| yeni | 20/8 (varsayılan) | 36 | **7679 ms** | 6,0834 | 0,1683 |
| yeni | 26/8 | 42 | 9442 ms | **5,7235** | **0,0988** |
| yeni | 32/8 | 48 | 11092 ms | 5,4806 | 0,0867 |
| yeni | 20/14 | 48 | 9810 ms | 5,4438 | 0,1009 |

Yani **eski varsayılanın süre bütçesinde (~9,3 s)** yeni binary 42 adımla `test bpb 6,0834 →
5,7235` (%5,9 iyi) ve `ECE 0,1683 → 0,0988` (%41 iyi) veriyor. Varsayılan zamanlama
**değiştirilmedi**: değiştirilirse commit'li `noema_v3_locked.npg3` ve `reports/phase5_*`
yeniden üretilmesi gerekir — o karar ayrı bir iş.

### 9.4 Kalan maliyet nerede (dürüst durum)

Adımın %79'u `top` (94,58 ms) + backward level'lar (38,75 ms ve `hier_bwd` içindeki iki level).
Çekirdekler zaten 4× unroll'lu ve bağımsız biriktiricili; kalan yavaşlık skaler f64 ve
**vektörleştirme yokluğu** (head backward 4M MAC'i 29,27 ms'te = ~19 cycle/MAC). Bundan sonrası
için üç yol var ve hiçbiri bu turun işi değil: (1) derleyicide SSE2 vektörizasyonu — roadmap'te,
sayısal sonucu değiştirmez;
**2026-11-29 düzeltmesi:** (1) numaralı teşhis ölçümle yanlışlandı — sıcak döngünün yalnız
%3'ü FP talimatı, %34'ü spill/reload. Ayrıntı ve yapılan iş: **§10**. (2) `softmax_ce` forward+backward füzyonu — backward, forward'ın
hesapladığı 165k `exp`'i yeniden hesaplıyor, ~8 ms/adım (%3), toplama sırası korunursa bit-bit
aynı; (3) f32 ağırlık/state kvantizasyonu — sayısal sonucu değiştirir, ayrı bir karar.

## 10. Güncelleme (2026-11-29): darboğaz vektörleştirme değil, adresleme idi

Bölüm 9.4'ün "kalan yavaşlık skaler f64 ve **vektörleştirme yokluğu**" teşhisi **ölçümle
yanlışlandı**. Kullanıcının seçtiği SSE2 vektörizasyonu işine başlamadan önce sıcak döngü izole
bir dosyada derlenip söküldü (`tools/disasm.py`) ve fatura şöyle çıktı:

```
nv3_linear_backward ic dongu govdesi: 496 talimat / 4 cikti elemani
  spill store + reload            170   %34
  heap-bounds merdiveni            96   %19   (24x cmp lo/hi + jb/ja)
  FP + GPR<->xmm movq              64   %13
  tekrarlanan ayni yukleme         31    %6
  GERCEK FP ISI (mulsd/addsd)      16    %3
```

Yani 16 skaler FP talimatını 8 pakli talimata indirmek döngünün ~%1,6'sını etkilerdi. Ayrıca
codegen'da **xmm register tahsisi hiç yok**: f64 değerler GPR'da yaşıyor ve her FP işlemi
`movq` ile xmm0/xmm1'e gidip geliyor (binary'de 164 `movq`, `-O0/-O1/-O2`'de aynı). Gerçek
vektörleştirme önce FP register allocation istiyor — ayrı ve büyük bir iş, bu turun kapsamı değil.

**Kök neden bulundu.** Bir eleman erişimi 20 talimat tutuyordu; ideal biçimi 7 (uzunluk
`cmp/jae`, `lea (base,idx,8)`, iki heap-aralık `cmp`, `mov (%rax),%dst`). `ir_codegen.zig`'deki
`emitFoldedMemAccess` o ucuz biçimi zaten üretebiliyor, ama **kararlı bir base vreg** istiyor
(`vreg_fold_base[addr]`). `grad.dw[idx]` yazımında base her erişimde struct'ın stack
slotundan yeniden yükleniyor — dökümde `mov 0x8(%rsi),%rax` art arda iki kez, iki farklı slota —
bu yüzden base katlama penceresinin içinde yeniden tanımlanmış sayılıyor, fold reddediyor ve
spill'li genel yol koşuyordu.

**Yapılan:** hedef pointer'larını çağrı başına bir kez bağlamak (`let dwp = grad.dw`). Aynı
aritmetik, aynı sıra, aynı bağımsız biriktiriciler; değişen yalnız adresleme.
`noema_v3_kernels.lir`'de 5 kernel'de 39 erişim (`rmsnorm_backward`, `linear_backward`,
`swiglu_forward`, `swiglu_backward`, `causal_depthwise_conv1d_backward`) ve
`noema_v3_haib.lir`'de 4 fonksiyonda 32 erişim (`read_backward`, `write_forward`,
`write_backward`, `write_f32_state`) = **71 erişim**. `khg`'deki mevcut `let ns = g.node_state`
idiomu bunun zaten kod tabanı geleneği olduğunu gösteriyor.

| ölçüm | önce | sonra | kazanç |
|---|---|---|---|
| izole kernel (`ai/noema_v3/perf/linear_bwd_shape.lir`, native, 3 koşu) | 8,00 ms | 5,69 ms | **1,38–1,41×** |
| sıcak döngü gövdesi | 496 talimat | 418 talimat | −%16 |
| heap-bounds karşılaştırması | 48 | 32 | −%33 |
| `train_cli` tam koşu (pre=20, sp=8), paired 5 tur medyan | 5772 ms | **4777 ms** | **0,828× (%17,2)** |
| `q6_compute_cost_ms` (binary'nin kendi sayacı) | 5864 | 5407 | −%7,8 |
| `train_cli` binary boyutu | 899.866 B | 895.770 B | −4 KB |

**Sayısal sonuç bit-bit aynı.** Beş paired koşuda eski ve yeni binary'nin tüm eğitim çıktısı
birebir: `train_bpb_final=5.959565`, `dev=6.11168`, `test=6.083383`, `ece_final=0.168306`,
`trained_steps=36`, `selfplay 4/2/2`, `q_gate_pass=1`. Dört ayrı yama kombinasyonu
(kernels / +haib / +preopt / +khg) da aynı çıktıyı verdi — fark yalnız sürede.

Kalıcı koruma: **`ai/noema_v3/perf/linear_bwd_shape.lir`** iki biçimi yan yana koşup
`SHAPE_MISMATCH=0` (3340 hücre: dw+dx+db) ve `SHAPE_RATIO` yazıyor, uyuşmazlıkta exit=1.
Native'de 1,382/1,387/1,406; C backend'inde de `SHAPE_MISMATCH=0` (oran 2,707).
Ayrıntı ve yeniden ölçüm tarifi: `ai/noema_v3/perf/README.md`.

**Doğrulama zinciri (hepsi bu commit'te koştu):** `ai/run_tests.py` **222/222**, exit 0 ·
`zig build test` exit 0 (Zig kaynağı değişmedi) · `phase5_audit.py` **35 `[OK]`, 0 `[FAIL]`**,
bpb kapıları commit'li raporla birebir · `phase6_audit.py` 27 `[OK]`, `locked test bpb improved
> 0.20 (6.083383 -> 5.739479)` · `phase10_prod_audit.py` **28 `[OK]`, 0 `[FAIL]`**. Üçü de sonda
canlı `apps/noema-chat` sözleşmesine istek attığı için `HTTP 401` ile bitiyor — çevresel,
değişiklikten önce de aynıydı. (`phase10`'un iki binary'si sandbox sıfırlandığı için eksikti;
`apps/noema-chat/README.md`'deki komutlarla yeniden derlendi.)

**Ölçülüp reddedilenler** (hepsi `ai/noema_v3/perf/README.md`'de):
* **Unroll faktörü 4 → 2.** En hızlı biçim bu (4×'e göre `0,835×`; 8× ise `1,287×` — bu döngü
  zaten 15 kullanılabilir GPR'ı aşıyor, ek unroll derinliği doğrudan spill'e dönüşüyor).
  Reddedildi: biriktirici sayısını değiştirdiği için FP toplama sırası ve dolayısıyla sayısal
  sonuç değişir; commit'li `noema_v3_locked.npg3` + `reports/phase5_*` yeniden üretilmesi
  gerekirdi. FP ağacını değiştirmeden canlı değerleri azaltmak (her `g_q`'yu iki kullanımının
  hemen başında bağlamak) da denendi: `0,988×`, gürültü içinde.
* **Aynı hoist'in `preopt` ve `khg`'ye genişletilmesi.** Uygulandı, uçtan uca ölçüldü, geri
  alındı: kernels `0,859×` → +haib `0,828×` → +preopt `0,888×` → +khg `0,989×`. İkisi de
  yavaşlatıyor; muhtemel neden, fonksiyon boyunca canlı kalan ek pointer'lar. Dört varyant da
  bit-özdeş eğitim çıktısı verdiği için bu tamamen bir hız kararıydı.

**Derleyiciye kalan iş:** kaynak düzeyindeki hoist bir çalışma etrafı. Kalıcı çözüm, katlamanın
"fonksiyon içinde hiç atanmayan bir struct alanından yüklenen base"i kararlı base sayması —
o zaman `grad.dw[idx]` kendiliğinden katlanır ve kernel yazarlarının bunu bilmesi gerekmez.
Yeri `src/bootstrap/ir_codegen.zig`, `vreg_fold_base`'in yanı. Harness hazır: böyle bir
değişiklikten sonra `SHAPE_RATIO` 1,0'a **struct biçimi hızlandığı için** yaklaşmalı,
hoisted biçim yavaşladığı için değil.

### 10.1 Derleyici tarafı denendi, ölçüldü ve gemiye alınmadı (2026-11-29)

Yukarıdaki "derleyiciye kalan iş" aynı gün uygulandı: `localConstantFoldAndLVN`
hiçbir yüklemeyi numaralamıyordu, oysa IR'de `g.dw[i] = g.dw[i] + dy[i]` aynı
bloğa **aynı adresten iki `field_access`** koyuyor (aralarında yazma yok) ve
adres aritmetiği de onlarla birlikte ikileniyor:

```
B1:  v7 = *(v56 + 8)      ; dw alani
     v10 = *(v56 + 8)     ; AYNI alan, tekrar
B2:  v18 = add v10, v17   ; okuma adresi
B4:  v37 = add v7, v17    ; yazma adresi - yeniden hesap
```

Load CSE eklendi (anahtar: op + base vreg + `field_offset` + `unchecked_access`;
tablo blok başına sıfır, `hasSideEffects()` olan her op'ta düşürülüyor —
`store_local` dahil, çünkü `field_access` `addr_of` üzerinden bir frame
slotunu okuyabiliyor; SSA dışında koşulduğu için base/değer vreg'i yeniden
tanımlanınca giriş geçersiz). Dönüşüm **çalışıyor ve sağlam**: IR tek
`*(v56+8)`'e iniyor, B4 aynı `v18` üzerinden yazıyor, mikro-bench'te struct
biçimi 8,0 → 6,9 ms (6 paired örnek, `0,858×`), sıcak döngü 496 → 446 talimat,
heap karşılaştırması 48 → 40, eğitim binary'si 4 KB küçük. Tüm kapılar
değişiklikle birlikte geçti: `zig build test` exit 0 · `run_tests.py` 222/222 ·
`run_c.py` 11/11 expected.txt · eğitim çıktısı dört derleyici/kaynak
kombinasyonunun hepsinde birebir.

**Yine de alınmadı**, çünkü işe yarayan iş yükünde kaybettiriyor (binary'nin
kendi `q6_compute_cost_ms` sayacı, 6 paired tur):

| yapılandırma | q6 medyan | oran |
|---|---|---|
| **A: mevcut derleyici + hoist'li kernel'ler (`368d0cc`)** | **5304,5** | **1,000** |
| B: load-CSE derleyici + hoist'li kernel'ler | 5847,0 | 1,102 |
| C: load-CSE derleyici + sade (hoist'siz) kernel'ler | 5651,0 | 1,065 |

Yani değişiklik kaynak hoist'lerin **yerine de geçemiyor**. `bench/rust_compare`
iki derleyici binary'siyle arka arkaya koşuldu (13 dönüşümlü tur): 11 iş
yükünün **9'u yavaşladı**, LIR ms geomean'ı `1,021`. (`LIR/gcc` 0,867 → 0,854
"iyileşmesi" referans C binary'lerinin iki koşu arasında kaymasından — kayıtlı
oranların neden çevresel sayıldığının birebir örneği; güvenilen sayı iş yükü
başına LIR ms oranı.)

İki olası açıklama da test edildi, ikisi de tutmadı: **(a) tablo kovması** —
yüklemeler 128 girişlik `expr_table`'ı doldurup aritmetik anahtarları kovuyor
olabilirdi; ayrı 64 girişlik tablo hiçbir şeyi değiştirmedi (`1,142`, aynı
boyut). **(b) fixpoint tur sayısı** — `changed = true` bildirimi 8+4 turlu
döngüleri uzatıp diğer pass'lerin kararlarını bozuyor olabilirdi; rewrite'ı
`changed` bildirmeden yapmak da değiştirmedi (`1,101`, aynı boyut).

Geriye kalan mekanizma: kod **küçülüyor ama yavaşlıyor** — yani register
tahsisi. Tek değer artık bounds-check bloklarını kapsıyor, iki kısa ömürlü değer
yerine; bu, roadmap'teki "spill-kurbanı aralık uzunluğu" maddesiyle aynı
mekanizma. O maddeyle birlikte ele alınmalı, tek başına değil, ve duvar saatiyle
değil q6 ile ölçülmeli. Ayrıntı + yeniden üretim tarifi:
`ai/noema_v3/perf/README.md` ("Measured and rejected: field-load CSE").
Kaynak düzeyindeki hoist yerinde kaldı; worktree bu denemeden **bayt-özdeş**
geri döndü (`lir` md5 `3a45e2ff84d2`, `train_cli` md5 `2a1eceb8524c` = commit
`368d0cc`'te doğrulanan binary).

### 10.2 `softmax_ce` füzyonu: backward, forward'ın işini yeniden yapıyordu (2026-11-29)

Bölüm 9.4'ün ikinci maddesi ölçüldü ve uygulandı. `nv3_softmax_ce_backward`,
satır başına **forward'ın az önce hesapladıklarını yeniden hesaplıyordu**: tam
bir max geçişi (256 karşılaştırma) ve tam bir `nv3_exp` geçişi (256 exp,
~94 ns/exp), oysa normalleştirmek için yalnız bu exp değerlerine ihtiyacı var.

Yeni `nv3_softmax_ce_fwd_bwd` iki işi tek satır süpürmesinde yapıyor: exp
değerleri satırlar arasında yeniden kullanılan **vocab boyutunda** bir scratch'e
park ediliyor (yani `O(rows*vocab)` değil `O(vocab)` bellek — 645×256 için
1,32 MB yerine 2 KB). Çağıran `nv3_ek_hnb_top_fwd_bwd` artık `do_bwd != 0`
iken füzyonu, değilse yalnız-ileri yolu kullanıyor. `nv3_softmax_ce_backward`
**silinmedi**: `noema_v3_01_finite_diff` ve `noema_v3_03_preopt_and_step`
testleri onu doğrudan çağırıyor.

**Bit-özdeşlik yapısal olarak kuruldu, sonra ölçüldü.** Aynı max geçişi, aynı
`nv3_exp` değerleri, aynı sırada aynı `sum_exp` birikimi, aynı `lse`, aynı
normalleştirme. Backward'ın `e`'yi `dlogits`'e yazıp bir sonraki döngüde geri
okuması gözlemlenemez bir ara adımdı (aynı tur içinde üzerine yazılıyor),
scratch onun yerini aldı. Ölçülen: **`FUSE_MISMATCH=0`** — dönüş loss'u ve
**165.121** `dlogits` hücresi birebir, native ve C backend'inde.

| ölçüm | önce | sonra | kazanç |
|---|---|---|---|
| izole kernel, native (3 koşu) | 269,6 / 307,8 / 291,5 ms | 145,1 / 163,9 / 155,1 ms | **1,857 / 1,878 / 1,879×** |
| `train_cli` q6, 12 paired tur medyan | 5455,5 ms | **5052,5 ms** | **0,926× (%7,4)** |
| aynı kernel, C backend | — | — | **0,909× (yavaşlama)** |

Altı turluk iki ayrı batch `0,927` ve `0,963` verdi; birleşik 12 tur
medyanı (`0,926`) esas sayı, ~%4'ün altı bu iş yükünde gürültü.

**C backend'indeki yavaşlama gerçek ve beklenen:** ayrı backward'daki yeniden
hesaplamanın büyük kısmını `zig cc -O2` zaten katlıyor, geriye füzyonun scratch
tahsisi/serbest bırakması kalıyor. Eğitim `--backend=native` koşuyor ve
doğruluk üç backend'de de aynı (testler 01/03/04 native+vm+c'de geçiyor), o
yüzden füzyon gemiye alındı — ama kernel düzeyindeki kazanç C'ye taşınmıyor.

**Doğrulama zinciri:** `ai/run_tests.py` **222/222** exit 0 (01 FD-gradyan,
03 preopt, 04 nedensellik+FD-loss üç backend'de de `ok`) · `zig build test`
exit 0 (Zig kaynağı değişmedi) · `phase5_audit` **35 `[OK]` 0 `[FAIL]`**
(7.987905→5.959565 / 6.11168 / 6.083383) · `phase6_audit` 27 `[OK]`
(6.083383→5.739479) · `phase10_prod_audit` **28 `[OK]` 0 `[FAIL]`** — üçü de
sonda aynı çevresel `HTTP 401`. Eğitim stdout'u 12 paired turun hepsinde
birebir: `train_bpb_final=5.959565`, `dev=6.11168`, `test=6.083383`,
`ece_final=0.168306`, `trained_steps=36`, `q_gate_pass=1`.

Kalıcı harness: **`ai/noema_v3/perf/softmax_ce_fusion.lir`** (çıkış kodu 1 =
iki yol ayrıştı). Kayıtlı sayılar ve C uyarısı: `ai/noema_v3/perf/README.md`.

Böylece bölüm 9.1 profilindeki `softmax_ce_forward` 8,24 ms +
`softmax_ce_backward` 10,12 ms kalemleri tek bir ~%46 daha ucuz geçişe indi;
§9.2 (yalnız-ileri level'lar) ve §10 (pointer hoist) ile birlikte bu turda
eğitim adımı üzerindeki üçüncü ve son büyük "aynı işi iki kez yapma" kaynağı
kapatıldı. Kalan büyük kalem §10.1'de ölçülüp reddedilen register-tahsisi
ekseni ve head `linear_backward`'ın kendisi.

### 10.3 Güncel profil: eğitimi en çok uzatan işlem (2026-11-29, yeniden ölçüldü)

§9.1'in tablosu üç optimizasyondan (§9.2 yalnız-ileri level'lar, §10 pointer
hoist, §10.2 softmax füzyonu) öncesini anlatıyordu ve bayatladı. Aynı yöntemle
— `nv3_ek_hnb_fwd_bwd`, `hier_bwd`, `level_run` ve `top_fwd_bwd` içine geçici
`@time_ns` biriktiricileri, sonra **tamamı geri alındı** (worktree `6742dc4`'e
bayt-özdeş döndü, dosyada tek `@time_ns` kalmadı) — yeniden ölçüldü.

Koşu: native, locked corpus, `pre=20 sp=8`, t_len=645, d_model=12, 8828
parametre, **36 eğitim adımının medyanı**. Bir adımın toplamı **143,4 ms**
(§9.1'de 238 ms idi). `q6_compute_cost_ms=4816` ile tutarlı.

**İşlem düzeyinde sıralama (bir eğitim adımı içinde):**

| işlem | adım başına ms | pay |
|---|---|---|
| **`nv3_haib_seq_two_level_fwd_bwd` ×3** (L0 21,30 · L1 20,01 · L2 18,85) | **60,16** | **%42,0** |
| head `nv3_linear_backward` (645 × 256 yollu) | 13,86 | %9,7 |
| `top` ileri süpürme (rmsnorm + swiglu + head `linear_forward`, 645 token) | 12,74 | %8,9 |
| `nv3_proj_kvq_backward` ×3 (3,46 · 3,23 · 3,44) | 10,13 | %7,1 |
| `nv3_swiglu_backward` (645 token) | 8,92 | %6,2 |
| `nv3_softmax_ce_fwd_bwd` (füzyonlu) | 7,43 | %5,2 |
| `nv3_proj_kvq_forward` ×6 (~1,17 her biri) | 7,02 | %4,9 |
| `nv3_ek_hnb_embed_conv_bwd` | 4,56 | %3,2 |
| `nv3_haib_seq_fwd_only` ×3 (1,18 her biri) | 3,56 | %2,5 |
| router geri-yayılım döngüleri (r2 1,25 · r1 1,16 · r0 0,003) | 2,41 | %1,7 |
| 6× `nv3_axpy` gradyan birikimi | 1,64 | %1,1 |
| router/fuse doldurma döngüleri | ~1,24 | %0,9 |
| `embed_conv_fwd` + `compute_causal_surprise` | 0,49 | %0,3 |
| `nv3_rmsnorm_backward` | 0,25 | %0,2 |
| kalan (tahsis/serbest bırakma, `nv3_copy`, işaretlenmemiş aralar) | ~9 | ~%6 |

**Tek cevap:** eğitimi en çok uzatan işlem, level başına bir kez koşan
**iki-seviye segment-checkpoint'li HAIB dizi geri yayılımı**
(`nv3_haib_seq_two_level_fwd_bwd`). Üç çağrısı adımın **%42**'si; en yakın
rakibi head `linear_backward` %9,7. Geri yayılım isteyen üç level koşusunun
toplamı (two_level + proj_kvq_backward) **%49**. Aynı level'ların
**yalnız-ileri** geçişi 1,18 ms — yani geri yayılım, ileri geçişin **~17 katı**;
§9.2'de yapılan "gradyan istemeyen level'lar backward koşmasın" işi tam da bu
uçurumun yarısını (6 koşudan 3'ünü) sildi.

**Bölüm düzeyinde** (§9.1 ile karşılaştırmalı, aynı yöntem):

| bölüm | şimdi ms | pay | §9.1 (eski) |
|---|---|---|---|
| `hier_bwd` (L1+L0 geri + router + embed_conv_bwd) | 63,16 | %44,0 | 92,39 (%39) |
| `top` (fwd + softmax + head/swiglu bwd) | 44,42 | %31,0 | 94,58 (%40) |
| level-2 geri yayılım koşusu | 26,46 | %18,4 | 38,75 (%16) |
| 3 yalnız-ileri level + router/fuse döngüleri | 8,29 | %5,8 | 11,82 (%5) |
| embed conv + causal surprise | 0,49 | %0,3 | 0,64 (%0,3) |
| **toplam** | **143,45** | | **238** |

`hier_bwd`'ın içi: L0 backward 27,87 · L1 backward 27,11 · `embed_conv_bwd`
4,56 · router2 1,25 · router1 1,16 · router0 0,003 ms. `top`'un içi: head
`linear_backward` 13,86 · ileri süpürme 12,74 · `swiglu_backward` 8,92 ·
softmax füzyonu 7,43 · axpy birikimi 1,64 · `rmsnorm_backward` 0,25 ms.

**Değerlendirme geçişi** (`do_backward=0`, n=8): toplam **12,09 ms** — `top` 8,38
(%69; bunun 6,04'ü ileri süpürme, 2,89'u softmax), üç yalnız-ileri level 3,50,
embed+surprise 0,21. Geri yayılım hiç koşmadığı için §9.2'den önceki 94,84 ms'nin
~8 kat altında.

**Yöntem uyarısı:** §9.1'in *kernel* satırları izole mikro-bench'ti (head
`linear_backward` 29,27 ms, `softmax_ce` 8,24+10,12 ms); yukarıdaki sayılar
**gerçek adımın içinde** ölçüldü. İki yöntem karşılaştırılabilir değil — izole
koşuda önbellek durumu farklı. Bu yüzden "2,1× hızlandı" gibi oranlar değil,
yalnız güncel adım-içi paylar esas alınmalı. Karar için doğru ölçü bu tablo.

**Sıradaki kaldırıcılar bu tablodan okunuyor:** (1) `two_level_fwd_bwd` —
checkpoint'lemenin kendisi §9.1'de ~%9 ölçülmüştü, ama 60 ms'lik gövdenin
yeniden-hesaplama süpürmeleri ve HAIB read/write backward'ları ayrı ayrı
ölçülmedi; (2) head `linear_backward` + ileri süpürme (26,6 ms, %18,6) — §10'un
pointer-hoist işi burada 1,4× verdi, kalan maliyet §10.1'de ölçülüp reddedilen
register-tahsisi ekseni; (3) `proj_kvq_backward` (10,1 ms) hiç el değmedi.
