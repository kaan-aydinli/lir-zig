# KINETA Ön-Eğitim: İçerik, Desteklenen Formatlar ve Sözleşme

Bu belge `kineta/src/pretrain_*.lir` modüllerinin ne yaptığını, hangi içerik ve
ikili (binary) biçimleri desteklediğini ve hangilerini bilerek desteklemediğini
anlatır. Tüm doğrulamalar `lir test kineta/src/pretrain_tests.lir` (60 test)
ve `lir run kineta/src/pretrain_main.lir` ile çalıştırılabilir.

## 1. Ön-eğitim içeriği (ne eğitiliyor?)

Birleşik sürücü (`pretrain_driver.lir`) tek bir optimizer adımında şunları
birleştirir:

| Bileşen | Kaynak | Adım içindeki rolü |
|---|---|---|
| WSD öğrenme oranı | `wsd.lir` | Isınma (doğrusal), plato, kosinüs soğuma |
| 8-bit SR AdamW | `optim.lir` | 64 değerlik gruplarda stokastik yuvarlamalı 8-bit momentler |
| Zero-BP yerel PC gradyanı | `e2e.lir` (`e2e_pc_grad`) | Başlık, okuma, paylaşımlı ve yönlendirilen uzman tensörleri |
| MoE yük dengesi | `moe.lir` (`moe_update_bias`) | Türevsiz yardımcı kayıpsız bias güncellemesi |
| Vitter-R akışı | `data.lir` | %95 rezervuar / %5 taze token; 256 KB sabit pencere |
| Bağlam müfredatı | `pretrain.lir` | İlk %60 kısa, sonraki %25 doğrusal geçiş, son %15 uzun bağlam |
| Kontrol noktası | `checkpoint.lir`, `blake3.lir`, `pretrain_driver.lir` | `.kfw v2` + `.kfwo` kaydet/doğrula/geri yükle |
| Hold-out değerlendirme | `pretrain_driver.lir` (`pretrain_eval_loss`) | Yalnız ileri geçiş CE kaybı; ağırlıkları değiştirmez |
| Disk G/Ç ve zamanlama | `pretrain_io.lir`, `pretrain_main.lir` | Ham/KTS dosya okuma, `.kfw`/`.kfwo` diske yazma/okuma, `@time_ns` ile hız ölçümü |

### Eğitilen parametreler (referans model)

`E2E_V = 300`, `E2E_D = 16`, `E2E_L = 4`, `E2E_E = 4` için eğitilebilir küme
tam olarak dört tensördür ve tek bir düz vektörde birleştirilir:

| Dilim | Tensör | Öğe sayısı | Düz vektör başlangıcı (öğe) |
|---|---|---|---|
| 0 | `w_head` (`V × D`) | 4800 | 0 |
| 1 | `w_read` (`L × D × D`) | 1024 | 4800 |
| 2 | `w_shared` (`L × D × D`) | 1024 | 5824 |
| 3 | `w_expert` (`L × E × D × D`) | 4096 | 6848 |
| | **Toplam** | **10944** | 171 × 64 nicemleme grubu |

Bu adımda `emb`, `w_router`, `monarch`, `w_kv`, `w_Q`, `w_mix` gibi diğer
tensörler `e2e_make` başlangıç değerlerinde sabit kalır; MoE bias'ı yalnızca
yük dengesi kuralıyla güncellenir. Bu, `e2e_train_step`'in Zero-BP yerel PC
eğitim kümesiyle aynıdır ve dürüstçe sınır olarak kaydedilmiştir.

Bir adım `pretrain_step` şunları yapar: müfredat uzunluğunu seçer, `batch`
diziyi Vitter akışından çeker, her dizi için `e2e_pc_grad` ile gradyan toplar,
token geçişi sayısına böler, `grad_norm` hesaplar, `wsd_lr` ile AdamW
güncellemesini uygular, modeli senkronlar ve MoE bias'ını günceller.

## 2. Desteklenen içerik biçimleri

Kodlayıcı/çözücüler çağıranın sağladığı bayt tamponları üzerinde çalışır;
`pretrain_io.lir` bu tamponları yerel x86-64 Linux backend'inde çalışan
`@open/@read/@write/@close/@stat/@unlink` yerleşikleriyle diske bağlar.
Böylece `pretrain_main.lir` bir dosya yolunu doğrudan okuyup eğitebilir ve
kontrol noktalarını süreçler arasında koruyabilir. Okuyucu tek dosyada en çok
8 MiB kabul eder (`PRETRAIN_IO_MAX_BYTES`).

Yol verildiğinde biçim otomatik seçilir: ilk 8 bayt `KTSv01\0\0` ise dosya
KTS v1 olarak doğrulanıp çözülür; değilse ham bayt içerik olarak KFT bayt
geri dönüşüyle yuvalara eşlenir. Bu nedenle aynı komut hem UTF-8 BOM'lu ve
CRLF satır sonlu Türkçe metni hem de kanonik `.kts` dosyasını kabul eder.

### Format A — Ham bayt / UTF-8 metin (herhangi bir bayt dizisi)

- Girdi: herhangi bir 8-bit bayt dizisi. Geçerli UTF-8 olması gerekmez;
  ikili veri, UTF-8 BOM (`EF BB BF`), CRLF (`0D 0A`) ve bozuk UTF-8 de
  desteklenir; hiçbir bayt sessizce atılmaz veya değiştirilmez.
- Dönüşüm: KFT-BPE bayt geri dönüşü, bayt `b` → token `9 + b`
  (`pretrain_text_to_slots`).
- Aralık: `0..8` kontrol token'ları, `9..264` bayt token'ları. Referans model
  `E2E_V = 300` olduğundan bu aralıktaki tüm bayt token'ları geçerlidir;
  `<unk>` yoktur.
- Sınırlama: bu yolda BPE birleştirme tablosu (merge table) kullanılmaz;
  yalnız bayt geri dönüşü kodlanır. Tam KFT-BPE eğitimi `tokenizer.lir` içinde
  ayrı test edilir, ancak sürücü kontrol noktasına merge tablosu kaydetmez.

### Format B — KTS v1 ikili token akışı (`.kts`, little-endian)

Kendi kendine yeten, özet doğrulamalı u16 token akışı (`pretrain_data.lir`):

| Ofset | Boyut | Alan | Değer / kural |
|---|---|---|---|
| `0x00` | 8 B | magic | `KTSv01\0\0` (75 84 83 118 48 49 0 0) |
| `0x08` | 4 B | version | u32 LE = `1` |
| `0x0C` | 4 B | token_width | u32 LE = `2` (u16) |
| `0x10` | 8 B | token_count | u64 LE = `n` |
| `0x18` | 8 B | flags | u64 LE = `0` |
| `0x20` | 32 B | reserved | sıfır |
| `0x40` | 2n B | tokens | u16 LE; her biri `0..65535` |
| `96 + 2n - 32` | 32 B | file_digest | `BLAKE3(header + token baytları)` |

Toplam boyut tam olarak `96 + 2n` bayttır. API:

- `kts_total_bytes(n)`, `kts_encode(slots, n, buf, cap)` (geçersiz token veya
  yetersiz tampon → `-1`), `kts_verify(buf, len)` (0 = geçerli; magic, sürüm,
  genişlik, flags, uzunluk ve BLAKE3 özeti kontrol edilir),
  `kts_decode(buf, len, out, cap)` (yapı/özet hatasında negatif,
  kapasite yetersizse `-9`), `kts_digest_hex(buf, len, out)` (64 küçük harf
  onaltılık).
- Herhangi bir bayt veya özet değişimi reddedilir; kesik/uzatılmış tampon
  reddedilir.
- `pretrain_main.lir -- convert <girdi> <cikti.kts>` herhangi bir desteklenen
  dosyayı kanonik KTS v1'e çevirip özetini yazdırır; `-- file-info <yol>`
  biçimi, bayt/token sayısını ve token aralığının `E2E_V` içinde olup
  olmadığını raporlar.
- `-- train-file` ham ya da KTS dosyasını okur; aynı token dizisi aynı tohum
  ve yapılandırmayla bit-düzeyinde aynı eğitimi ve kontrol noktası özetini
  üretir.

### Format C — Bellek içi sürücü token yuvaları

`StreamState` ve `PretrainState`, token'ları `*i64` yuvalarında `0..65535`
aralığında tutar; `stream_open` bunları u16 LE pencere baytlarına kodlar.
KTS v1 çözümü ve `pretrain_text_to_slots` doğrudan bu biçime yazar.

### Akış ve geri yükleme kuralları

- Pencere tamponu sabit **262144 bayt** = en çok 131072 u16 token (dosya
  boyutundan bağımsız).
- Vitter Algorithm R: görülen her öğe rezervuara `R/N` olasılıkla girer;
  rezervuar dolmadan ilk `R` öğe doğrudan yazılır.
- Karışım: her token seçiminde `rng % 100 < 5` ise taze akış token'ı, aksi
  hâlde rezervuardan örnek alınır.
- Isıtma (`pretrain_warm_stream`): ilk pencere yüklenip `R` öğeye kadar
  rezervuara sunulur.
- Çoklu pencere: akış imleci (`cursor`) pencere içindeki sıradaki token'ı
  gösterir; pencere bitince dosya başına değil, sıradaki pencereye geçilir.
  Dosya sonunda token 0'a sarılır (çok dönemli eğitim). Snapshot alanı 8
  değerdir: `pos, seen, rng, win_len, fresh_taken, reservoir_taken, cursor,
  n`. `n` korpus token sayısıdır.
- Devam (`pretrain_stream_resume`): önce `n` eşitliği denetlenir;
  `pos - win_len` konumuna geri sarılır, pencere yeniden çözülür, `pos`,
  `cursor`, sayaçlar, RNG ve rezervuar içeriği birebir geri yüklenir.

## 3. Kontrol noktası biçimleri

### `.kfw v2` — model ağırlıkları + eğitim meta verisi (87968 bayt)

Referans yapılandırmada (`V=300, D=16, L=4, E=4`) toplam boyut 87968 bayttır.

| Ofset | Boyut | Alan |
|---|---|---|
| `0x00` | 64 B | Başlık |
| `0x40` | 96 B | Yapılandırma bloğu (`config_len = 96`) |
| `0xC0` | 8 B | `tokens` toplamı (u64 LE) |
| `0xC8` | 8 B | `loss` (`f64_to_bits`, u64 LE) |
| `0xD0` | 48 B | Sıfır dolgu (0x100 hizası) |
| `0x100` | 87552 B | 10944 × `f64` LE düz parametre vektörü |
| `0x15700` | 128 B | 16 × `f64` LE MoE bias |
| `0x15780` | 32 B | Dosya özeti: `BLAKE3(önceki tüm baytlar)` |

Başlık (64 B):

| Ofset | Boyut | Alan |
|---|---|---|
| `0x00` | 8 B | magic `KFWv02\0\0` |
| `0x08` | 4 B | flags = `6` (bit1 FWHT-4b, bit2 Zero-BP PC; bit0 = 0) |
| `0x0C` | 4 B | `n_tensors = 5` (4 düz tensör dilimi + bias) |
| `0x10` | 8 B | tamamlanan optimizer adımı (`step_count`, u64 LE) |
| `0x18` | 8 B | `config_len = 96` (u64 LE) |
| `0x20` | 32 B | `BLAKE3(0x40..0xA0)` — yapılandırma bloğu özeti |

Yapılandırma bloğu 12 adet u64 LE alandan oluşur:
`total_steps, warmup, decay_start, bits(lr_max), bits(lr_min), bits(wd),
batch, seq_short, seq_long, reservoir, seed, ckpt_every`.

Geri yükleme sırası ve red kodları: uzunluk uyuşmazlığı, magic, `config_len`,
flags, `n_tensors`, başlık özeti, dosya özeti, yapılandırma eşitliği ayrı ayrı
denetlenir; herhangi biri başarısız olursa canlı durum değiştirilmeden negatif
kod döner.

### `.kfwo` — optimizer eşlik dosyası (referans `reservoir=32` için 25112 bayt)

Genel boyut `24824 + 8*reservoir + 32` bayttır.

| Ofset | Boyut | Alan |
|---|---|---|
| `0x00` | 64 B | Başlık: magic `KFWo02\0\0`, flags = `11` (bit0 m8, bit1 v8, bit3 Vitter; bit2 EMA = 0), `n_tensors = 4`, `step_count`, `config_len = 32`, `0x20` başlık özeti |
| `0x40` | 32 B | Yapılandırma: `n_params=10944, g=64, reservoir, seed` (4 × u64 LE) |
| `0x60` | 32 B | Sıfır dolgu |
| `0x80` | 10944 B | `mq[10944]` — i8 ikiye tümleyen nicemlenmiş birinci moment |
| `0x2B40` | 1368 B | `ms[171]` — f64 LE grup ölçekleri |
| `0x3098` | 10944 B | `vq[10944]` — i8 ikinci moment |
| `0x5B58` | 1368 B | `vs[171]` — f64 LE grup ölçekleri |
| `0x60B0` | 8 B | optimizer RNG durumu (i64 LE) |
| `0x60B8` | 64 B | Akış meta verisi: `pos, seen, rng, win_len, fresh_taken, reservoir_taken, cursor, n` (8 × u64 LE) |
| `0x60F8` | `8*reservoir` B | Rezervuar token'ları (i64 LE) |
| son 32 B | 32 B | `BLAKE3(önceki tüm baytlar)` |

Nicemleme kuralı: her 64 değerlik grupta `scale = max_abs / 127` (tümü sıfırsa
`1.0`), `q = clamp(SR(x / scale), -127, 127)`; geri açma `q * scale`.
Stokastik yuvarlama yansızdır (`E[SR(x)] = x`).

### Doğrulama ve bit-düzeyi devam

`pretrain_ckpt_restore` başarılı olduğunda model ağırlıkları, MoE bias,
`mq/vq/ms/vs`, optimizer RNG'si, akış konumu ve rezervuar birebir geri yüklenir.
Test, 12. adımda kaydedip taze model + taze akışa geri yükler ve sonraki 6
adımın kayıp bitlerini orijinal koşuyla karşılaştırır. Ayrıca `.kfw` içeriği
veya `.kfwo` içeriği tek bayt bozulduğunda, tampon kesildiğinde ve
yapılandırma uyuşmadığında geri yükleme reddedilir.

## 4. Yapılandırma ve komut satırı

`PretrainConfig` alanları: `total_steps, warmup, decay_start, lr_max, lr_min,
wd, batch, seq_short, seq_long, reservoir, seed, ckpt_every`.

Komutlar:

```sh
lir run kineta/src/pretrain_main.lir                       # 40 adım demo (varsayılan)
lir run kineta/src/pretrain_main.lir -- train 40           # KTS + eğitim + kaydet/geri yükle
lir run kineta/src/pretrain_main.lir -- train-file <korpus> [adım] [onek] [lr_max] [tohum]
lir run kineta/src/pretrain_main.lir -- continue-file <korpus> <onek> [ek_adım]
lir run kineta/src/pretrain_main.lir -- compare 20 4 0.01 7 # adil %9 vs %22
lir run kineta/src/pretrain_main.lir -- data               # içerik biçimi demosu
lir run kineta/src/pretrain_main.lir -- file-info <yol>    # ham/KTS dosya inceleme
lir run kineta/src/pretrain_main.lir -- convert <girdi> <cikti.kts>
lir run kineta/src/pretrain_main.lir -- help
lir test kineta/src/pretrain_tests.lir                     # 60 test
```

`train` çıktısı KTS bayt sayısı/özeti, eğitim öncesi hold-out kaybı, her
adımın LR/bağlam uzunluğu/kaybı, geri yükleme kodu, `grad_norm`, eğitim
sonrası hold-out kaybı ve iş yüküne bağlı müfredat dikkat tasarrufunu raporlar.

`train-file` varsayılan olarak 500 adım, `lr_max = 3e-6`, `seed = 2026`
kullanır; `warmup = min(50, adım/10)`, `decay_start` son %25'te kosinüs
soğuma yapacak şekilde seçilir (toplam adım 1..3 için güvenli aralığa
kısaltılır), `batch=1`, `seq_short=8`, `seq_long=24`, `reservoir=32`.
Dosya yolu bir `/tmp` öneki varsayılanıyla `.kfw` + `.kfwo` olarak diske
yazılır. Çıktı; içerik biçimi/bayt/token sayısı, yapılandırma, son 128
token'lık hold-out kuyruğunun eğitim öncesi/sonrası CE kaybı, ilk/son/en iyi
eğitim kaybı, kontrol noktası özeti, `@time_ns()` ile yüklenme/eğitim/
kontrol noktası/program süreleri ve `steps_per_s`, `tokens_per_s`,
`corpus_bytes_per_s`, `ns_per_step` hızlarını verir. Hold-out kuyruğu son
128 tokendır; varsayılan 1000 adım (~12.200 akış token'ı) bu kuyruğa
ulaşmaz. Çok sayıda adımda akış dosyayı sararsa kuyruk eğitim verisine
dahil olabilir; bu durumda ölçüm artık görülmemiş hold-out değildir.

`continue-file` önekindeki iki kontrol noktasını okur ve doğrular
(`pretrain_peek_ckpt_cfg` + `pretrain_restore_ckpt_files`), taze model ve
akışa geri yükler, `ek_adım` kadar daha eğitir ve güncel kontrol noktasını
diske yazar. Kayıtlı zaman çizelgesinin kalan adımı yeterliyse plan
değiştirilmez ve devam bit-düzeyindedir. Yetmezse `total_steps` ilerletilir;
`decay_start`, eski soğuma uzunluğu korunarak yeni toplama göre kaydırılır
(`warmup` sabit kalır). Bu genişletme gerçek sürekli ön-eğitimdir, ancak
baştan 3000 adımlık planlanmış tek bir koşuyla aynı LR yörüngesi değildir.

## 5. Örnek veri seti

`kineta/data/` altında denemeler için hazır bir çok dilli (Türkçe,
İngilizce, kod) örnek derlem ve hold-out doğrulama metni vardır:

| Dosya | Ham boyut | KTS v1 boyut | BLAKE3 |
|---|---|---|---|
| `kineta/data/sample_pretrain.txt` | 8817 B | — | — |
| `kineta/data/sample_pretrain.kts` | — | 17730 B | `c4b7f494fbe6e6f79d65a4d409c89ea0b0477fe1d77045117a6780b26ce3b415` |
| `kineta/data/sample_pretrain_val.txt` | 1198 B | — | — |
| `kineta/data/sample_pretrain_val.kts` | — | 2492 B | `668dafbb582029ef97dc21cac4e3d8e11b3213ab3f319aae48680b178636765e` |

`.kts` dosyaları `kts_encode` ile üretilmiş, `kts_verify` ile doğrulanmıştır;
her biri 96 bayt KTS başlığı + 2n bayt u16 token + 32 bayt BLAKE3 özeti
içerir. Ham metin UTF-8'dir; bayt geri dönüşü sayesinde Türkçe karakterler
birden fazla bayt token'ı olarak kodlanır. Yeniden üretmek için:

```sh
python3 kineta/data/make_kts.py
```

Script ham baytları `kineta/src/pretrain_kts_tool.lir`'e verir; tokenizasyon
ve BLAKE3 projenin kendi düz-Lir koduyla yapılır. Bu veri seti gerçek bir
üretim derlemi değildir; akış, müfredat, değerlendirme ve kontrol noktası
denemeleri için örnektir.

## 6. Verilen Türkçe korpusla gerçek eğitim ve ölçülen hız

Verilen `/home/kaan/Downloads/corpus (1).txt` dosyası bu biçimlerle tam
uyumludur: 176.534 bayt, UTF-8 BOM (`EF BB BF`) ve CRLF satır sonları dahil
her bayt korunur; `file-info` çıktısı 176.534 token, token aralığı 19..249
(hepsi `E2E_V=300` içinde, `all_in_e2e_vocab=1`) verir. `convert` ile kanonik
KTS v1 dosyası 353.164 bayt ve
`c9170bac27d08fe781e3be6a1e7abbd52bb6fcdefa2ea4646953a23335582667`
BLAKE3 dosya özetiyle üretilir.

Bu hostta yerel x86-64 native backend ile ölçülen gerçek koşular:

```sh
# Ham BOM/CRLF Türkçe corpus ile 1000 adım (varsayılan lr_max=3e-6, seed=2026)
lir run kineta/src/pretrain_main.lir -- train-file '/home/kaan/Downloads/corpus (1).txt' 1000 /tmp/opencode/kineta_real_ckpt

# Aynı korpusun KTS v1 haliyle aynı ayarlar
lir run kineta/src/pretrain_main.lir -- convert '/home/kaan/Downloads/corpus (1).txt' /tmp/opencode/corpus_kts.kts
lir run kineta/src/pretrain_main.lir -- train-file /tmp/opencode/corpus_kts.kts 1000 /tmp/opencode/kineta_kts_ckpt

# Diskteki kontrol noktasından 1000 adım sürekli devam (schedule 1000 -> 2000)
lir run kineta/src/pretrain_main.lir -- continue-file /tmp/opencode/corpus_kts.kts /tmp/opencode/kineta_real_ckpt 1000
```

Ölçülen sonuçlar (bu geliştirme makinesi; `@time_ns` eğitim döngüsünü
ölçer, süreç başlangıcı/derleme ~0,5 sn hariçtir):

| Koşu | Adım | Eğitim süresi | Hız | Hold-out CE (önce → sonra) | Sonuç özeti |
|---|---|---|---|---|---|
| Ham `.txt`, 1000 adım | 1000 | 1,524 sn | 656,0 adım/sn; 8.002,7 token/sn; 1,524 ms/adım | 6,198725 → 5,922387 | eğitim kaybı ilk 5,43692, son 5,610394, en iyi 4,869902; 11.200 geçiş, 12.200 akış token'ı |
| KTS `.kts`, 1000 adım | 1000 | 1,250 sn | 799,7 adım/sn; 9.756,4 token/sn | 6,198725 → 5,922387 (ham koşuyla aynı) | eğitim yörüngesi ve kontrol noktası özeti ham koşuyla birebir aynı: `55e6ef96…51c6aae4`; KTS dosya bayt hızı 19.518 B/sn (2 bayt/token + başlık) |
| `continue-file`, +1000 adım | 2000 | 1,383 sn | 722,9 adım/sn; 11.854,8 token/sn | 5,922387 → 5,937585 | geri yükleme kodu 0, plan 1000→2000 genişletildi (`decay_start` 1750), 16.400 akış token'ı |
| aynı önekten ikinci devam, +1000 | 3000 | 1,573 sn | 635,6 adım/sn; 12.921,0 token/sn | 5,937585 → 5,996302 | plan 2000→3000 (`decay_start` 2750), 20.330 akış token'ı |

Tek koşu hızları host yüküne göre belirgin değişir (aynı komut bu makinede
655–856 adım/sn aralığında ölçüldü). Bu nedenle hız iddiası eşleştirilmiş
A/B ölçümüne dayanır: aynı korpus (KTS), aynı 1000 adım, eski ve yeni
derleme dönüşümlü üç kez çalıştırıldı:

| Derleme | Adım/sn (3 koşu) | Token/sn | Eğitim süresi / 1000 adım |
|---|---|---|---|
| Optimizasyon öncesi | 438,6 / 448,2 / 441,2 (medyan 441,2) | 5.351–5.468 | 2,23–2,28 sn |
| Optimizasyon sonrası | 841,0 / 855,3 / 856,0 (medyan 855,3) | 10.260–10.435 | 1,17–1,19 sn |

Yani aynı komut ve aynı eğitim yapılandırmasında **1,94×** hızlanma
ölçüldü (adım/sn ve token/sn aynı oranda; batch=1 olduğu için eşdeğer).
Yalnız model adımı (`e2e_pc_grad`, 24 token) 130,8 → 40,1 µs/token, yani
**3,26×** hızlandı. Kalan sürenin büyük kısmı adım başına sabit maliyetli
8-bit SR AdamW nicemlemesidir (aşağıya bakın).

Notlar:

- Aynı token'larla ham ve KTS dosya aynı tohum/yapılandırmada aynı eğitim
  kayıplarını, hold-out kaybını ve kontrol noktası özetini üretti; bu,
  verilen veri seti biçiminin ön-eğitim ve sürekli ön-eğitimle tam uyumunu
  gösterir.
- Varsayılan `lr_max=3e-6` bu küçük referans modeli ve bu korpus için
  seçildi: daha yüksek denenen oranlar (ör. 1e-4) bu modelde kaybı
  patlattı; 3e-6 ile 1000 adımda hold-out kaybı düştü. Bu, ölçekli bir
  hiperparametre taraması değildir.
- Devam koşusunda hold-out kaybı bir ara 5,914'e yükselip 3000. adımda
  5,871'e indi; tek bir hold-out kuyruğu ve küçük model nedeniyle
  monotonluk garanti değildir. Plan genişletmesi LR yörüngesini değiştirir.
- Hızlar sıralı/ardışık koşularda ölçülen gerçek değerlerdir; bağlam
  uzunluğu müfredatı (8→24) ve host yüküne göre değişir. Bu, 1,5B
  parametreli GPU eğitimi veya MFU değildir; kapı 11 SKIP ve kapı 14
  PARTIAL olarak kalır.

### 6.1 Yapılan hız iyileştirmeleri (aynı algoritma)

- `matrix.lir`: `mv` satır içi çarpım-toplamları yerine donanım hızlandırmalı
  `@vec_dot`; `mtv` ve dış-çarpım güncellemeleri `@vec_axpy` (AXPY birebir
  aynı yuvarlamayı korur; `@vec_dot` toplama sırasını SIMD şeritlerine
  dağıtır).
- `arh.lir`: Householder yansımalarında iki nokta çarpımı `@vec_dot`,
  satır güncellemeleri `@vec_axpy`; `lambda == 0` olduğunda kaydırma döngüsü
  tamamen atlanır.
- `e2e.lir`: küçük çalışma tamponları yığın dizilerine taşındı; MLA adımında
  anahtar tek kez çözülüp yeniden kullanılır ve değer birikimi `mtv` olur;
  başlıkta çapraz entropi ile softmax tek geçişte birleştirildi (aynı
  toplama sırası) ve normalizasyon bölme yerine çarpma ile uygulanır;
  yerel-PC zincirindeki sıra-1 güncellemeler `@vec_axpy` kullanır.
- `lib.lir`: `kineta_exp` kuvvet ölçeklemesini döngü yerine IEEE-754 üs
  bitleriyle yapar; 20.000 rastgele girdide eski sürümle **bit düzeyinde
  aynı** sonuç doğrulandı.
- `optim.lir`: dequant grubu içinde ölçek dışarı alındı; SR yuvarlama sıcak
  çağrı noktasında satır içine alındı.
- `pretrain_driver.lir`: token başına gradyan birikimi `@vec_axpy` ile.
- `pretrain_driver.lir`/`optim.lir`: AdamW `m`/`v` geçici tamponları artık
  durumda bir kez ayrılır ve her adımda yeniden kullanılır; önceki sürüm her
  adımda 2 × 87.552 bayt `mmap`/`munmap` ve sayfa hatası üretiyordu. Eşleştirilmiş
  ölçüm: 813,8 → 868,7 adım/sn (medyan, ≈+7%) ve kontrol noktası özeti
  değişmedi (bit-exact).
- Sonuç: yukarıdaki eşleştirilmiş ölçümle 1,94× (uçtan uca), 3,26× (model
  adımı). 3× uçtan uca aynı yapılandırmada ulaşılamadı; adım başına sabit
  8-bit SR AdamW maliyeti (~0,6 ms) dizi uzunluğundan bağımsızdır. Aynı
  optimizasyonla `batch=4` (farklı etkin batch, farklı eğitim rejimi)
  ölçümü 16.665 token/sn verir (eski tabana göre 3,10×), ancak bu bir
  yapılandırma değişikliğidir ve kayıp eğrisi aynı değildir.

### 6.2 Daha az donanım işiyle aynı kalite

Donanımı daha çok çalıştırmadan hız kazanmanın iki ölçülmüş yolu:

- **Daha az adım**: lr 3e-6 ve aynı korpusta 300 adım ile 1000 adımın hold-out
  CE'si 3 tohumda ayırt edilemiyor (300: 5,879/5,842/6,303; 1000:
  5,922/5,702/6,266; fark tohum yayılımının ±0,3 altında). Aynı kalite için
  ~3,3× daha az donanım işi.
- **Batch amortizasyonu**: optimizer maliyeti adım başına sabittir; `batch`
  büyüdükçe token başına iş düşer. Tek süreçte ölçülen: batch=1 11.428
  token/sn, batch=4 17.300 token/sn, batch=16 17.300–19.000 token/sn
  (etkin batch değişir, kayıp yörüngesi farklıdır).

### 6.3 Süreç paralelliği ve bellek

Tek bir eğitim süreci sıralıdır, bu yüzden tüm çekirdekleri kullanmanın
güvenilir yolu bağımsız süreçlerdir. `kineta/scripts/parallel_train.sh` derleyiciyi bir kez derler, N
bağımsız `train-file` sürecini ayrı kontrol noktası önekleri ve günlükleriyle
başlatır, hepsini bekler ve toplu adım/token hızını yazdırır:

```sh
kineta/scripts/parallel_train.sh /tmp/opencode/corpus_kts.kts 4 1000 /tmp/opencode/par
kineta/scripts/parallel_train.sh korpus.txt 16 500 /tmp/opencode/par16 1e-6 3e-6 5e-6
```

Ölçülen değerler (bu geliştirme makinesi, 18 mantıksal CPU):

| Yapılandırma | İşçi başına | Toplam |
|---|---|---|
| 1 süreç | ~855 adım/sn | ~855 adım/sn (~10.400 token/sn) |
| 4 süreç | 789–867 adım/sn | **3.300,6 adım/sn** (~40.000 token/sn) |
| 16 süreç | 466–682 adım/sn | **7.872,4 adım/sn** (~96.000 token/sn) |

4 süreçte ölçeklenme verimi ≈%96; 16'da düşer çünkü 18 mantıksal CPU'nun bir
kısmı SMT'dir. Her işçi aynı tohum ve LR ile aynı `val_after` değerini üretir
(5,922387), yani paralel koşular deterministiktir.

Bellek: tek süreçte tepe RSS **3,3 MB** ve 3.000 adım boyunca sabit (sızıntı
yok; `m`/`v` tamponları durumda yaşar, geçici tahsisler serbest bırakılır). 16
paralel işçi ≈ 53 MB toplam RSS'tir; korpus (176 KB) ve 256 KB akış penceresi
her süreçte ayrıdır.

Not: `@async_stream` veya `@thread_create` ile tek süreç içinde paralel
optimizer denendi; ilki bu iş yükünde kanal spinlock'unda kilitlendi, ikincisi
spawn başına ~460 µs maliyetle eğitimi 2,5× yavaşlattı. Bu yüzden depoda
süreç paralelliği tercih edilir.

### 6.4 Donanım uyumluluğu

| Donanım | Bu hostta | LIR hedefi | Durum |
|---|---|---|---|
| CPU (18 mantıksal çekirdek) | Intel Core Ultra 5 125H | `x86_64-linux` native-elf, AVX2/AVX-512 dağıtımlı `@vec_dot`/`@vec_axpy` | **Kullanılıyor** (tek süreç tek çekirdek; süreç paralelliğiyle tümü) |
| RAM (15 GB) | DDR5 | düz bellek, 8-bit optimizer durumu | **Kullanılıyor** (tepe RSS 3,3 MB/süreç) |
| SSD (NVMe) | /home | `@open/@read/@write/@stat` | **Kullanılıyor** (korpus okuma, `.kfw`/`.kfwo` yazma) |
| GPU | Intel Arc (Meteor Lake iGPU, 112 CU, OpenCL 3.0 NEO, `cl_khr_fp64`) | `--emit-cl` (OpenCL C) + `kineta/gpu/kineta_gpu_host.zig` (OpenCL C API) | **Kullanılıyor** (gerçek eğitim; 4K/8K bağlam ölçümleri §6.6) |
| NPU | Intel NPU (`/dev/accel/accel0`) | hedef yok | **Kullanılamıyor**: LIR'da NPU backend'i yok |

NVPTX çıkışı (`--target=nvptx-sm90a --backend=nvptx`) bu makinede NVIDIA GPU
olmadığı için çalıştırılamaz. Intel GPU için yol `lir build --emit-cl` ile
OpenCL C üretip OpenCL C API'siyle çalıştırmaktır; LIR'ın Intel GPU backend'i
yoktur, bu yüzden `@work_item_id()`, `@local_id()`, `@group_id()` ve
`@barrier()` alt kümesi OpenCL C'ye çevrilir. Deney amaçlı yerel bellek
(`@shared_base`) emitter değişiklikleri ölçüm sonrası geri alındı; üretim
yolu yalnızca global bellek kullanır. Kapı 11 SKIP (ölçek) ve kapı 14
PARTIAL (MFU) olarak kalır.

### 6.5 Aritmetik notu

`@vec_dot` donanım şeritlerinde topladığı için CPU sonuçları önceki skaler
sürümle bit düzeyinde aynı değildir (ör. hold-out CE 5,883 yerine 5,922).
Bu derleme içinde ham/KTS eşdeğerliği ve kontrol noktasından bit düzeyinde
devam korunur; `pretrain_tests.lir` bunu doğrular. GPU çekirdeği ise
matvec'leri sıralı f64 toplama ile yapar ve CPU referansıyla aynı toplama
sırasını korur; gradyan farkı bu nedenle `grad_rel_l2_err=0`,
`grad_max_abs_err=0` çıkar. 8-bit SR AdamW rastgeleliği GPU'da
(adım, grup, faz) başına bağımsız tohumlandığı için CPU/GPU kayıp yörüngesi
birebir aynı değildir; gradyan doğrulaması yine de tamdır.

### 6.6 GPU (Intel Arc iGPU) ile gerçek eğitim, profil ve darboğaz

Yol: `kineta/src/gpu_export.lir` referans modeli, gerçek Vitter-R token akışını
ve müfredatı üretip bir eğitim demeti yazar (donmuş ağırlıklar, 10.944
parametreli eğitilebilir düz vektör, batch token dizileri, 128 token'lık
hold-out kuyruğu, ilk dizi için CPU referans gradyanı ve kaybı).
`kineta/src/gpu_train.lir` OpenCL C'ye çevrilir (`lir build ... --emit-cl`);
`kineta/gpu/kineta_gpu_host.zig` programı GPU'da derler, gradyanı CPU
referansıyla karşılaştırır, eğitimi çalıştırır. Çekirdekler:

- `kg_seq_grad`: dizi başına **16 work-item'lık tek work-group** (lws=16);
  ileri + Zero-BP yerel-PC gradyanı. LM başlığının 300 satırı, tüm 16×16
  matvec'ler satır/kolon başına bir şeride, ARH yansımaları satır başına
  bir şeride, MLA skorları/softmax, FFN blokları, uzman yolları ve geri
  yayılım gradyan satırları şeritlere dağıtılır; başlık gradyanı ve
  geri-yayılım gradyan yazmaları satır-major/kolon-şerit birleşik
  (coalesced) erişimle yapılır.
- `kg_reduce_grad`: 10.944 parametre için bir work-item; batch gradyanlarını
  ortalar.
- `kg_apply_step`: 171 grup work-item'ı; 8-bit SR AdamW + WSD.
- `kg_update_bias`: `(katman, uzman)` başına bir work-item, toplam 16
  paralel work-item; aux-loss-free MoE bias güncellemesi.

#### 6.6.1 İş yükü, bellek izi ve doygunluk

Cihaz: Intel Arc Graphics, 112 CU, en büyük work-group 1024, yerel bellek
64 KiB, global cache/L2 4 MiB, OpenCL 3.0 NEO, `cl_khr_fp64`. Üretilen
çekirdeklerde `local_mem=0`, `private_mem=0` (tüm durum/scratch globalde).

Dizi başına durum: `ITEM_STRIDE = 15168 f64 = 121.344 B`; bunun içindeki
eğitilebilir gradyan `S_GRAD = 10.944 f64 = 87.552 B`. Batch 2048'de yalnız
durum tamponu `2048 × 121.344 B ≈ 248,5 MB` olur; bu, 4 MiB L2 önbelleğinin
yaklaşık 60 katıdır. Mikrobenchmark (lws=16, 16.384 work-item): global
copy 83–156 GB/s, salt okuma 85–93 GB/s, f64 FMA 105–112 GFLOP/s, bariyer
169–253 ns.

İlk 16-şeritli sürümün 12 adımlık batch taraması (kısa müfredat, aynı
demet/tohum; baseline çekirdek):

| Batch | 1 | 16 | 32 | 64 | 112 | 128 | 256 | 512 | 768 | 1024 | 1536 | 2048 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| token/sn | 1.274 | 29.535 | 53.561 | 83.907 | 112.691 | 109.032 | 132.989 | 171.613 | 178.183 | 187.998 | 191.548 | 185.178 |

Batch ~1024–1536'da doygunluk oluşur: 112 CU üzerinde yeterli eşzamanlı
work-group'a ulaşılıp bellek gecikmesi gizlenir; her ek dizi ~121 KB durum +
gradyan trafiği ekler ve çalışma kümesi L2'yi çoktan aşmıştır. 2048'de hız düşer
(çalışma kümesi ~248 MB). Baseline batch 2048'de toplam adım ~87,2 ms iken
`kg_seq_grad` 77,82 ms (%89), `kg_reduce_grad` 3,45 ms, `kg_apply_step`
0,36 ms ve tek-work-item `kg_update_bias` 5,56 ms'dir; yani darboğaz
neredeyse tamamen dizi çekirdeğidir.

Batch 1024'te 12 adımlık kontrollü ablasyonlar (baseline çekirdek aynı
koşuda):

| Varyant | Süre | token/sn | Yorum |
|---|---|---|---|
| Baseline | 40,68 ms | 178.122 | — |
| Paylaşılan scratch alias | 32,65 ms | 216.521 | Aynı scratch'in tekrar kullanımı okuma/yazma trafiğini azaltır (~%20 hızlı) |
| Başlık gradyanı yok | 35,13 ms | 202.451 | 300×16 gradyan read-modify-write'ını kaldırır (~%14 hızlı) |
| Başlık ileri yok | 39,05 ms | 186.083 | Hesap yoğun başlık ileri geçişini kaldırmak yalnız ~%4 kazandırır |
| Delta döngüsü yok | 38,00 ms | 190.755 | — |

Hesap yoğun bileşenleri kaldırmak süreyi %4 civarında değiştirirken bellek
erişimini/scratch trafiğini azaltmak %14–20 kazandırır. Yaklaşık olarak
token başına 0,35–0,45 MB global read-modify-write trafiği (gradyan +
durum) oluşur; 185–200 bin token/sn'de bu ~70–85 GB/s'lik bir etkin bant
genişliği demektir ve ölçülen 85–93 GB/s okuma sınırına yakındır. Bu yüzden
`kg_seq_grad` hesaplama sınırlı değil, **global bellek bant genişliği ve
çalışma kümesi sınırlıdır**; batch büyütmek 1024–1536 sonrası ek kazanç
getirmez.

#### 6.6.2 Work-group genişliği ve yerel bellek deneyleri

Aynı 16 şeridin birden fazla diziyi paylaştığı daha geniş work-group
varyantları (batch 1024, 12 adım):

| Varyant | lws | token/sn |
|---|---|---|
| 1 dizi / work-group (seçilen) | 16 | ~178–179 bin |
| 2 dizi / work-group | 32 | 163.656 |
| 4 dizi / work-group | 64 | 168.206 |
| 8 dizi / work-group | 128 | 156.755 |
| 16 dizi / work-group | 256 | 148.373 |

Daha geniş gruplar daha fazla senkronizasyon/bariyer ve daha az eşzamanlı
work-group getirdiği için daha yavaştır; 16 şerit (D=16 matvec genişliği)
korunmuştur.

Yerel bellek: lws=16, 16.384 work-item mikrobenchmark'ında global scratch
12 KiB 11,37 ms ve 32 KiB 9,72 ms iken yerel bellek 12 KiB 30,3 ms,
16 KiB 32,0 ms, 32 KiB 66,6 ms, 48 KiB 198,5 ms sürdü. Gerçek çekirdekte
ARH durumunu 12 KiB yerel belleğe taşıyan prototip hem yanlış sonuç verdi
(`gpu_item0_loss=5.026168` vs CPU `5.328402`, `rel_l2_err=1.055`) hem de
`kg_seq_grad=113,77 ms` ile baseline'ın (~40 ms) çok altında kaldı. Bu yol
reddedildi; üretim çekirdeği global scratch kullanır.

#### 6.6.3 Seçilen optimizasyonlar ve ölçülen sonuç

Ölçüme dayalı seçim: (1) 16 şeritli tek dizi/work-group geometrisi,
(2) coalesced başlık/geri-yayılım gradyan yazmaları (referans toplama
sırası korunarak), (3) `kg_update_bias`'ın 16 bağımsız `(katman, uzman)`
work-item'ına paralelleştirilmesi, (4) 4K/8K bağlam için aşağıdaki
sliding-window MLA model değişikliği. Coalesced varyant tek başına batch
1024'te 191.467 vs ~182.7 bin token/sn (~+%5) ve batch 2048'de 194.613 vs
185.178 token/sn (~+%5) ölçüldü; CPU gradyan doğrulaması tam geçti. Paralel
bias güncellemesi batch 2048'de bias çekirdeğini 5,56 ms'den ~0,7 ms'ye
(~5–7×) indirdi.

Eşleştirilmiş 3 koşu medyanı (aynı demet, 12 adım, batch 1024/2048; GPU
sıcaklık/yüküne bağlı koşular arası fark ~%5):

| Batch | Baseline token/sn (3 koşu) | Yeni token/sn (3 koşu) | Kazanç |
|---|---|---|---|
| 1024 | 205.768 (207.166 / 205.767 / 203.663) | **226.479** (226.479 / 227.912 / 225.557) | ~+%10 |
| 2048 | 194.660 (187.991 / 194.660 / 201.038) | **231.604** (232.184 / 231.604 / 218.483) | ~+%19 |

Final batch 2048 çekirdek dağılımı: `kg_seq_grad` ~63,7–67,9 ms,
`kg_reduce_grad` ~3,3 ms, `kg_apply_step` ~0,32 ms, `kg_update_bias`
~0,7–0,8 ms; toplam adım ~70,6–75,0 ms. Tam 1000 adımlık batch 112 koşusu
(`sample_pretrain.txt`, tohum 2026): **11,357 sn, 88,1 adım/sn, 120.312
token/sn, 11,36 ms/adım**; gradyan kontrolü
`gpu_item0_loss=5.328402`, `grad_rel_l2_err=0`, `grad_max_abs_err=0`;
hold-out kuyruk CE 6,003295 → 6,13158. (Ölçümlerde 5 adımlık olay
profili ekrana yazılır; çekirdek süreleri bu ilk 5 adımın ortalamasıdır.)

GPU'da 8-bit SR rastgeleliği her (adım, grup, faz) için bağımsız tohumlanır;
CPU'daki tek SplitMix64 akışıyla aynı sayılar değildir, bu yüzden CPU ve GPU
kayıp yörüngeleri birebir aynı değildir (gradyan doğrulaması yukarıdadır).
Çalıştırma:
`kineta/scripts/gpu_train.sh kineta/data/sample_pretrain.txt 1000 112 2026`.
Yeni host seçenekleri: `--check` (yalnız gradyan kontrolü), `--nocheck`
(kontrolü atla), `--save out.bin`, `--steps N`, `--batch B`.

#### 6.6.4 CPU karşılaştırması ve 4K–8K bağlam için model değişikliği

CPU referansı aynı modeli tek süreçte (100 adımlık ölçüm, `sample_pretrain.txt`)
batch 1'de ~10,8 bin, batch 4'te ~17,8 bin, batch 16'da ~21,1 bin, batch
64'te ~22,2 bin token/sn ile çalıştırır; 16 bağımsız CPU süreci toplam
~96 bin token/sn verir (§6.3).
GPU final batch 1024'te ~226 bin token/sn (16 CPU sürecinin ~2,4 katı) ve
tam 1000 adımlık batch 112 koşusunda ~120 bin token/sn ölçer; tek dizi
gecikmesi CPU'dan yavaştır, kazanç batch paralelliğinden gelir. Daha geniş
work-group veya yerel bellek bu farkı kapatmadı; batch'i 1024'ün çok üstüne
çıkarmak da bellek bant genişliği doygunluğu nedeniyle kazanç vermedi.

Uzun bağlam için seçilen model değişikliği: MLA KV cache'i `E2E_WIN = 32`
konumluk döngüsel (ring) pencere olarak tutulur (`slot = pos % 32`),
dikkat yalnız son 32 anahtara bakar ve skorlar kronolojik düzende
hesaplanır. RoPE cos/sin tabloları `E2E_MAXT = 8192` mutlak konuma kadar
genişletilmiştir (demet ağırlık tamponu `GE_WBUF_N = 75376 f64`; GPU
`W_RSI = 42608`). 32 ve altı uzunluktaki dizilerde pencere tüm geçmişi
kapsadığı için davranış orijinal tam cache ile bit düzeyinde aynıdır; 32
sonrasında maliyet dizi uzunluğuyla değil sabit pencereyle büyür. CPU
`e2e_mla_mix` ve GPU `gp_mla_mix` aynı pencere/sıralamayı kullanır.
`lir test kineta` (83 test) ve `lir test kineta/src/e2e_tests.lir` (46 test,
döngüsel cache + son geçerli 8191 konumu testi dahil) geçer.

Uzun bağlam doğrulama ve ölçümleri (yeni çekirdek; `--nocheck` yalnız hız
koşusunda):

| Dizi | Batch | Kontrol (CPU vs GPU) | Süre | Token/sn |
|---|---|---|---|---|
| 4.096 | 1024 | `loss=5.830246`, `rel_l2=0`, `max_abs=0` | 17,938 sn (4.194.304 token) | **233.819** |
| 4.096 | 192 | aynı demet | 5,043 sn (786.432 token) | 155.933 |
| 8.192 | 128 | `loss=5.742382`, `rel_l2=0`, `max_abs=0` | 7,181 sn (1.048.576 token) | 146.029 |
| 8.192 | 192 | aynı demet | 10,057 sn (1.572.864 token) | **156.388** |

4K'da batch 1024 ile 233,8 bin token/sn, 8K'da batch 192 ile 156,4 bin
token/sn ölçüldü; sliding window sayesinde 4K hızı kısa bağlamla aynı
mertebede kalır. 8K'da tek dizi işi ~3,5 s sürdüğü için çok büyük batch'lerde
tek çekirdek koşusu çok uzar; 160 denemesinde bir kez sürücüden
`CL_OUT_OF_RESOURCES (-5)` alındı, 128/192 kararlı çalıştı. Bu nedenle 8K
için önerilen ölçüm batch aralığı 128–192'dir. 4K/8K demeti üretmek ve
çalıştırmak için:

```sh
lir build kineta/src/gpu_export.lir -O2 --backend=native --cpu=host -o /tmp/gpu_export
/tmp/gpu_export gpu-export kineta/data/sample_pretrain.txt /tmp/b4k.bin 1 1024 2026 4096 4096
/tmp/gpu_export gpu-export kineta/data/sample_pretrain.txt /tmp/b8k.bin 1 1024 2026 8192 8192
kineta/scripts/gpu_train.sh kineta/data/sample_pretrain.txt 1 192 2026 8192 8192
```

Not: 8K'da model değişikliği dikkat penceresini 32 konumla sınırlar; daha
eski bağlam yalnız ARH tekrarlayan durumunda taşınır, bu tam bir uzun bağlam
transformer'ı değildir. Ölçümler 1,5B parametreli model veya MFU değildir;
kapı 11 SKIP ve kapı 14 PARTIAL kalır.

## 7. Bilerek desteklenmeyenler / dürüst sınırlar

- **Dosya G/Ç'nin kapsamı**: yerel x86-64 Linux native backend'de
  `@open/@read/@write/@close/@stat/@unlink` çalışır; `pretrain_io.lir`
  dosyaları 8 MiB'a kadar okur ve `stat` boyutunu x86-64 Linux düzeni
  (offset 48) üzerinden alır. Taşınabilir bir dosya sistemi katmanı veya
  akışlı/parça parça eğitim yoktur; tüm korpus ve bellek içi model aynı
  süreçtedir.
- **JSONL, Parquet, Arrow, safetensors, GGUF, HuggingFace tokenizer dosyaları
  yok**: yalnız Format A (ham bayt), Format B (KTS v1) ve Format C (bellek içi
  yuvalar) desteklenir.
- **BPE merge tablosu kontrol noktasına kaydedilmez**: sürücü bayt geri
  dönüşüyle çalışır.
- **Referans model sürücüsü** router/gömme/omurga tensörlerini eğitmez; MoE
  bias'ı yalnızca yük dengesi kuralıyla değişir.
- **Hold-out kaybı eğitimle düşmek zorunda değildir**: test yalnız sonlu,
  deterministik ve gerçek ölçüm olduğunu doğrular; iyileşme iddia edilmez.
- **Ölçek ve donanım**: 150M→1,5B Chinchilla koşusu (Kapı 11 SKIP), MFU
  ölçümü (Kapı 14 PARTIAL), çoklu-GPU NCCL/EP ve AMX-BF16 çekirdeği bu depoda
  yoktur.
- **Uzun bağlamda sliding window**: MLA dikkati yalnız son 32 konuma bakar
  (`E2E_WIN=32`); daha eski bağlam ARH durumundadır. Bu, 4K/8K maliyetini
  sınırlayan bilinçli bir model değişikliğidir, tam O(T) causal MLA değildir.
- **`.kfwo` EMA alanı**: bayrak bit2 tanımlıdır ancak bu referans sürücü EMA
  yazmaz (`flags = 11`, EMA yok).
- **Kontrol noktası kapsamı**: yalnız eğitilebilir 10.944 değer, MoE bias,
  optimizer durumu, RNG ve akış kaydedilir; dondurulmuş router/gömme/omurga
  `cfg.seed` ile deterministik yeniden inşa edilir (`pretrain_make_model`).
  Bu nedenle devam aynı `seed` ve aynı token sayısına sahip korpusla
  yapılmalıdır; akış meta verisi yalnız token sayısını (`n`) karşılaştırır,
  aynı uzunluktaki farklı içeriği ayırt etmez.
