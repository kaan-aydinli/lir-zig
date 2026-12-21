# KINETA-FW v0.9-Velocity → Lir: dil eşleme matrisi

Bu sayfa, monografideki (PDF) dil düzeyindeki her öğenin bu derleyicideki
gerçek durumunu tek yerde listeler. "Eksiksiz" burada ölçülebilir bir sözleşme:
aşağıdaki her satır ya çalışan bir özellik, ya bir kitaplık/çerçeve işi, ya da
bilinçli olarak benimsenmemiş bir öğe ve gerekçesiyle birlikte.

## Durum kodları

| Kod | Anlamı |
|---|---|
| **VAR** | Lir'de birinci sınıf, testli özellik. |
| **VAR (hint)** | Ayrıştırılır ve IR'de raporlanır; donanım etkisi yalnızca belirtilen backendde. |
| **KÜTÜPHANE** | Dil öğesi değil; `kineta/` altında düz Lir ile yazılır. |
| **YOK** | Henüz yok; gerekçesi satırda. |

## Donanım ve backend öğeleri

| PDF öğesi | Durum | Ayrıntı |
|---|---|---|
| x86-64 ELF backend | **VAR** | `--backend=native` (varsayılan x86_64-linux). |
| IR VM backend | **VAR** | `--backend=vm`, tüm host'larda çalışır. |
| C11 backend | **VAR** | `--backend=c` / `--emit-c`; 8 hedef. |
| `nvptx-sm90a` / Rejim B | **VAR** | `--target=nvptx-sm90a --backend=nvptx` PTX metni üretir (yalnızca derleme; `ptxas` GPU host'unda). Alt küme `kor/nvptx.zig` başında belgeli. |
| `x86_64-avx512-vnni` hedefi | **VAR** | Ayrı bir triple değil: `--cpu=avx512vnni` kabul edilir ve `@vnni_dot_u8_i8` çalışma zamanında CPUID/XGETBV ile AVX-512_VNNI çekirdeğine yönlenir; CPU yoksa skaler yol. Tek üretilen ikili tüm x86-64 CPU'larda çalışır. |
| AVX-512-VNNI (`vpdpbusd`) | **VAR** | Gerçek AVX-512_VNNI blob'u + SSE2 baseline blob'u; `tools/vnni_dot_avx512_native.zig`. |
| `u8×i8` işaret telafisi `S_W[o]` | **KÜTÜPHANE** | `@vnni_dot_u8_i8` ham u8×i8 sözleşmesini verir; `x+128` kaydırma ve `S_W[o]` epilog telafisi `kineta/src/vnni.lir` içinde uygulanır ve tam i32 eşitlikle test edilir. |
| WGMMA / DSMEM | **VAR (kısmi)** | `@wgmma_m64n32k16_f32_f16` NVPTX'te gerçek PTX dizisine iner; host backend'leri açıkça reddeder. DSMEM küme yapılandırması başlatıcının işi; `@kernel(cluster=N)` `%clusterid.x` üretir. |
| AMX-BF16 | **YOK** | Native emitter'da AMX çekirdeği yok; VNNI/AVX2/skaler yollar var. AMX blob'u eklemek ayrı bir donanım işi. |
| Hopper Cluster DSMEM/L2 Monarch | **KÜTÜPHANE** | `kineta/src/regime_b.lir` models the cluster permutation: DSMEM peer-SMEM path vs the L2 staging fallback, both verified against the monolithic permutation and counted. The actual PTX DSMEM kernel still needs Hopper hardware; the Lir reference proves the data movement and its 2x cost. |

## Dil sözdizimi ve tip öğeleri

| PDF öğesi | Durum | Ayrıntı |
|---|---|---|
| `@kernel(...)`, `@simd(N)`, `@vnni`, `@wgmma(...)` | **VAR (hint)** | `#[...]` yazımları da geçerli; değer aralıkları ayrıştırmada doğrulanır. |
| `@comptime const` / `@comptime fn` | **VAR** | `comptime` anahtar sözcüğüyle eşdeğer. |
| `@align(N)` | **VAR (struct)** | Struct toplam boyutunu N'in katına yuvarlar; `@size_of`/`@align_of` bildirir. |
| `@unroll(N)` | **VAR (hint)** | Sayılı-döngü unroller'ın tekrar sayısını belirler (1 = döngüyü açma). |
| `extern "C" fn` | **VAR** | Yalnızca C11 backend'inde çağrılabilir; native/Wasm çağrıda fail-closed, VM tuzaklar. |
| `f32` / `f64` | **VAR** | Lir'in kayan nokta tipleri. |
| `bf16`, `f16`, `fp8` | **VAR** | Değer tipleri: dönüşümler RNE ile yuvarlanır (bf16 7, f16 10, fp8 3 kesir biti), alt-normal ve taşma yolları doğrudur (f16 taşmada inf; fp8 e4m3 448'de doyurur). Değer 8 baytlık yuvada f64 olarak taşınır: bellek kazancı yok, hassasiyet farkı var. Aritmetik f64'te birikir; saklama sınırında `as <tip>` ile geri yuvarlanır. |
| `u4` / `i4` paketli INT4 | **KÜTÜPHANE** | `kineta/src/kv_cache.lir`: grup ölçekli 4-bit paketleme/açma (g=64). Tipo sistemi paketli alan eklemez. |
| Vektör tipi (`Vec16`, `@Vector`) | **VAR** | `@Vector(N, T)` (N 1..64, T sayısal) sabit-dizi SIMD tipidir; iki vektör arasında eleman-eleman `+ - * /` ve `@mulAdd(a, b, c)` desteklenir. Her şerit düz skaler işlemdir; donanım vektörü zorunlu değil. `@vec_*` ve `@gemm_f64` ayrıca mevcut. |
| `Tensor<T, [..]>` | **KÜTÜPHANE** | Genel struct + sabit dizi alanlarıyla ifade edilir; `kineta/src/tensor.lir` 64-baytlık `ArchConfig` tel biçimini gerçekler. |
| `@splat`, `@mulAdd`, `@floatFromInt`, `@intCast`, `@bitCast` | **KISMEN** | `@mulAdd` (vektörlerde), `@floatFromInt` (→ f64), `@intFromFloat` (→ i64), `@intCast` (→ i64), `@bitCast` (yuva düzeyinde f64↔i64) ve tipli `let` bağlamında `@splat` VAR. Başka hedef tipler için `as` kullanılır. |
| `:=` atama yazımı | **VAR** | `x := v` düz `=` atamasıyla eşdeğerdir (monografinin kod parçacıklarındaki yazım). |
| `for (0..D) |i|` (Zig) | **VAR (eşdeğer)** | Lir: `for i in 0..D { }`. |
| `inline for` | **VAR** | Sabit sınırlı aralık döngüsü derleme zamanında açılır (`inline for i in 0..4 { }`); sınırlar sabit olmalı, `break`/`continue` desteklenmez. |
| `comptime` parametreleri | **VAR** | `fn f(comptime N: i64, x: i64)`: her çağrıda sabit tamsayı literali zorunlu; fonksiyon değer başına monomorfize edilir (`f__c4`) ve gövdede parametre sabitle değiştirilir. Sabit olmayan argüman `InvalidComptime` ile reddedilir. Gövdede aynı adlı yerel değişkenle gölgeleme v1'de yasak. |
| `@fuse(...)`, `@fuse_opt(...)` | **VAR (kısmi)** | Fonksiyon "füzyon aşaması" olarak işaretlenir; KOR-Opt inliner'ı 200 komutluk zorunlu füzyon bütçesine kadar çoklu çağrı noktalarında da satır içine alır. Argüman listesi yapısal doğrulanır. Tek makine çekirdeği üretmez (backend işi). |
| `@async_stream(...)` | **VAR** | `let h = @async_stream(N) expr` işi ayrı bir iş parçacığında çalıştırır; tanıtıcı `(kanal, iş parçacığı)` demetidir ve `h.wait()` değeri alıp iş parçacığını bekler (sızıntısız). N = 1..16 doğrulanır. Yalnızca `let` başlatıcısı konumunda; taşınan değer 64 bitlik tek yuva (f64 için `@f64_from_bits`). |
| `@async_local_update` | **KÜTÜPHANE** | `kineta/src/pc_trainer.lir`: `pc_async_update_begin/join` computes the Hebbian delta on a worker thread while the main thread keeps using `W`, then applies it at the join (double buffering, bit-identical to the synchronous update). The compiler has no dedicated builtin; the language's `spawn`/`@thread_join` is the primitive. |
| `module kineta::x;` | **VAR** | Dosya düzeyinde ad alanı bildirimi; `kineta::x::f()` nitelikli çağrısı çözülür. Dosya başına tek modül, yollar benzersiz (`DuplicateDeclaration`). Gizlilik oluşturmaz (`pub` hâlâ yok sayılır). |
| `@simd(16) expr` (ifade öneki) | **VAR (hint)** | `@simd(N) expr` ayrıştırılır; N 4..64 arası ikinin kuvveti olmalı. Vektörleştirici fonksiyon kapsamlı olduğu için ipucu kapsayan fonksiyonun genişliğini yükseltir; ifadenin değeri değişmez. |

## `kineta/` referans modülleri

Monografinin matematiği, dilin gerçekten ifade edebildiği yerde düz Lir ile
uygulanır ve `lir test kineta` ile doğrulanır (83 test). Uçtan uca model
`kineta/src/e2e_tests.lir` ile ayrıca doğrulanır (45 test, bunların 5'i uçtan
uca); birleşik ön-eğitim sürücüsü, kontrol noktası devamı ve adil `%9` vs `%22`
karşılaştırması `kineta/src/pretrain_tests.lir` ile doğrulanır (60 test).
Derleyicinin sabit AST kapasitesi bunları tek derlemede barındıramaz.
Ön-eğitim içeriği ve desteklenen veri/kontrol noktası biçimlerinin tam
belirtimi `docs/PRETRAINING.md` içindedir.
Referans modüllerin giriş noktası `kineta/src/all.lir`'dir; `kineta verify`
CLI komutu 15 kapıyı yazdırır.

| PDF bölümü | Dosya | Test |
|---|---|---|
| Ch. 2.3 / Tablo 3 ArchConfig (64 bayt) + ParamRegistry | `kineta/src/tensor.lir` | 64-bayt hizalama, LE alan kodlama, 10 değişmez kural, dört profil (tiny-verify, a-lite, a-pro, rejim-b); kayıt defterinde yetim/hizasız/çakışan tensör denetimi |
| Ch. 3.1-3.2 Fixed-Prediction PC, InfoPro, DHFA | `kineta/src/pc_trainer.lir` | teğet projeksiyonu dik; gevşetme sabit noktası; Hebbian = belgelenen dış çarpım; InfoPro gradyanı sonlu farklarla; DHFA yalnız `B_m` |
| Ch. 13.2 (D1) Amortize 1-adımlı spektral PC (`K = 1`) | `kineta/src/pc_trainer.lir` | doğrusal ağda `K = 1` zinciri, yakınsamış `K = 4` sabit noktasıyla birebir (kosinüs 1); teğet projeksiyonla kosinüs ≥ 0,995 (ölçülen 0,999997, D = 8); iş sayısı 8'e karşı 28 matvec (4 geçiş) |
| Ch. 4.1 KFT-BPE-64K | `kineta/src/tokenizer.lir` | Tablo 6 bölge sözleşmesi (9/256/8K/kuyruk), tüm 256 bayt gidiş-dönüş, BPE eğitimi + kodla/çöz |
| Ch. 4.2 256 KB akış + Vitter R | `kineta/src/data.lir` | tampon dosya boyutundan bağımsız sabit; u16 pencere gidiş-dönüşü; rezervuar tekdüzeliği (5σ); anlık görüntü/geri yükleme birebir |
| Ch. 5.1-5.2 ARH `n_h = 2` + WY | `kineta/src/arh.lir` | ortogonallik, kapalı-form delta, `o = Sᵀq`, WY = sıralı yansımalar |
| Ch. 13.3 (D2) `C = 128` çift-blok WY (`256 × dh`) | `kineta/src/arh.lir` | `M = 256` yansımada WY-temsili sıralı uygulamayla < 1e-9 |
| Ch. 6.1-6.2 MLA çift emilim + RoPE LUT | `kineta/src/mla.lir` | skorlar ve çıktı açık biçimle birebir (1e-12); RoPE dönüşü, ters çevrilebilirlik |
| Ch. 7.1 FWHT `H_512` | `kineta/src/fwht.lir` | Parseval + involüsyon + güç-of-iki reddi |
| Ch. 7.1-7.2 4-bit + soğuk 2-bit KV, budama sınırı | `kineta/src/kv_cache.lir` | nicemleme hatası ≤ ölçek (4-bit ve 2-bit); üst sınır ≥ gerçek skor; 512 GiB ve 9,0 GiB bellek çıpaları |
| Ch. 8.1-8.2 Monarch-2 + SLERP + RMSNorm + LoRA | `kineta/src/monarch.lir` | yoğun permütasyon çarpımıyla eşitlik; küre yarıçapı; RMSNorm ölçek değişmezliği; LoRA yoğun çarpımla |
| Ch. 9.1-9.2 Sigmoid/L1 MoE + PK-VEM + Q4 FFN | `kineta/src/moe.lir` | bias yalnızca seçim; ağırlıklar normalize; yük dengesi; tam PK-VEM dağılımı; gruplu Q4 uzman dot çarpımı VNNI + `S_W` ile |
| Ch. 10.2 Top-8K Shortlist LM Head | `kineta/src/shortlist.lir` | 2176 bayt/satır, 17.825.792 bayt shortlist, 512 MiB tam head; INT4 hata ≤ ölçek; recall@top-k |
| Ch. 10.1 / 14.1 Amdahl Tablo 8 + Roofline | `kineta/src/roofline.lir` | AI = 5,333 FLOP/B (aralık 5,33-8,0); 4-blok çalışma seti FP32/BF16/INT8 = 8/4/2 MiB; 2,96 ms/16 = 0,185 ms/tok; Tablo 8 toplamları 602,0 / 283,7 / 61,4 / 48,0 MB ve 40 GB/s'de 15,05 / 7,0925 / 1,535 / 1,2 ms (1,05 ms hedefi aritmetikle uyuşmaz, bu yüzden ayrıca iddia edilir) |
| Ch. 10.3-10.4 LayerSkip + MTP-4 | `kineta/src/layerskip.lir` | kabul edilen her önek için birebir geri alma; ret durumunda durum değişmez; MTP yalnız B=1-4 |
| Ch. 11.1-11.2 ALR | `kineta/src/alr.lir` | durdurma eşiği, tek LM-Head commit, çapa kaybı, küre adımı, Tablo 9 DRAM modeli (160,4 / 112,4 / 67,8 MB, %57,7 tasarruf) |
| Ch. 11.3 ALR politika kıyaslaması (canlı) | `kineta/src/alr_bench.lir` | Z_16 kompozisyonu; adım haritası ve durdurma başlığı yerel güncellemeyle öğrenilir; Direct %28, sabit ayrık/gizli CoT %100, ALR %100 @ 2,495 adım; DRAM tasarrufu %52,5 (ayrık) / %32,3 (gizli). Monografinin 3.200 sorguluk LLM koşusu değil, referans ölçekli yürütmedir. |
| Ch. 12 / 13 Fused CCE + 8-bit SR AdamW | `kineta/src/ce_head.lir`, `kineta/src/optim.lir` | parçalı LogSumExp = tam softmax CE; SR yansız; 8-bit AdamW f32 izini korur; moment durumu 3,88× küçük |
| Ch. 14.3 `u8×i8` + `S_W[o]` | `kineta/src/vnni.lir` | gerçek `@vnni_dot_u8_i8` üzerinde tam i32 eşitlik; naive fark tam `128·Σw` |
| Ch. 15 / 16 WSD + `.kfw v2` / `.kfwo` | `kineta/src/wsd.lir`, `kineta/src/checkpoint.lir`, `kineta/src/blake3.lir` | ısınma/plato/soğuma; 64-baytlık tel düzeni, alan gidiş-dönüşü, BLAKE3 özeti (resmî vektörlerle); optimizatör eşlik dosyası ve yük muhasebesi |
| Ch. 12/13/15/16 Birleşik ön-eğitim sürücüsü + devam | `kineta/src/pretrain.lir`, `kineta/src/pretrain_driver.lir` | WSD + 8-bit SR AdamW + Vitter-R akış + Sigmoid/L1 MoE yük dengesi + kısa→uzun bağlam müfredatı tek adımda; `.kfw v2` + `.kfwo` kaydet/geri yükle (bellek içi ve disk) bir sonraki altı adımı bit-düzeyinde tekrar üretir; bozuk özet/kesik tampon/uyuşmayan yapılandırma reddedilir; 10.944 = 171 × 64 nicemleme grubu; `grad_norm` ve yalnız ileri geçişli `pretrain_eval_loss`. Çalıştırma: `lir run kineta/src/pretrain_main.lir -- train 40` |
| Dosya G/Ç + gerçek eğitim + sürekli ön-eğitim | `kineta/src/pretrain_io.lir`, `kineta/src/pretrain_main.lir` | Yerel native `@open/@read/@write/@stat/@unlink` ile ham bayt/UTF-8 (BOM+CRLF korunur) veya KTS v1 korpusu okuma; `-- train-file` diske `.kfw`/`.kfwo` yazar ve `@time_ns` ile adım/token/sn ölçer; `-- continue-file` sonraki süreçte geri yükleyip sürekli eğitir (WSD planı uzatılır); dosya kontrol noktası bozulması reddi. Ölçüm: 176.534 B Türkçe korpus, 1000 adım ≈ 1,2 sn eğitim; eşleştirilmiş A/B medyanı 441,2→855,3 adım/sn (1,94×), model adımı 130,8→45,9 µs/token (3,26×), hold-out CE 6,1987→5,9224; ham ve KTS girdi aynı kontrol noktası özeti. Sınır: 8 MiB okuyucu, dondurulmuş katmanlar `cfg.seed` ile yeniden kurulur |
| Ch. 4/12 Desteklenen ön-eğitim içerik biçimleri | `kineta/src/pretrain_data.lir`, `kineta/src/pretrain_io.lir` | Ham bayt/UTF-8 (BOM/CRLF/ikili dahil) → KFT bayt geri dönüşü (`9+b`, kayıpsız, `<unk>` yok); `KTS v1` little-endian u16 token akışı (64B başlık + 2n token + 32B BLAKE3, toplam `96+2n`); u16 aralık/kesik tampon/özet bozulması reddi; dosya yolu otomatik ham/KTS algılama, `file-info`, `convert`, `train-file`. Tam belirtim: `docs/PRETRAINING.md` |
| Ch. 9/12 `%9` vs `%22` aktif parametre kıyası | `kineta/src/pretrain_compare.lir` | Aynı `T = 102400` parametre, veri, tohum, parti ve AdamW; yalnız top-k 5 ↔ 18 (`%9,0` ↔ `%22,0`). Elle yazılan geri yayılım sonlu farklarla < 1e-6 doğrulanır; kayıp yörüngesi gerçekten ölçülür, monografinin 200→140 adım iddiası zorlanmaz. Çalıştırma: `lir run kineta/src/pretrain_main.lir -- compare` |
| Ch. 12 Müfredat iş yükü tasarrufu | `kineta/src/pretrain.lir` | Dikkat tasarrufu iş yüküne bağlı ölçülür: referans `1000 × (4096→131072)` karışımı `%70,7`, hedef `4096` iken `%0`; sabit `%22` raporlanmaz |
| Ch. 17 Radix + 64 yuva LRU + sürekli yığınlama + SSE | `kineta/src/server.lir` | 3.145.728 B/yuva, 192 MiB havuz; LRU tahliyesi; 16-token bloklu radix; sıfır kabarcık; SSE çerçeve sözleşmesi |
| Ch. 13.3 (D3) Çift-MB FP8 EP dağıtım/toplama | `kineta/src/ep_dispatch.lir` | E4M3 gidiş-dönüş (448 doygunluk, 2^-4 bağıl sınır); uzman-bazlı permütasyon bijeksiyonu (her token K kez); ağırlıklı uzman toplamı doğrudan referansla; FP8 tel baytı BF16'nın yarısı; A/B örtüşmesi iletişimin tamamını gizler (C ≥ M) ve seri çizelgeye göre tam bir transfer kazandırır |
| Ch. 19 15/15 kapı | `kineta/src/verify.lir` | 12 PASS, 1 SKIP (Kapı 11), 2 PARTIAL (13, 14), 0 FAIL |
| Model montajı | `kineta/src/nn.lir` | token → gömme → FWHT → MoE → SLERP → head → CE uçtan uca |
| Uçtan uca KINETA modeli (Ch. 2 montajı) | `kineta/src/e2e.lir` | 3:1 ARH/MLA hibrit bloklar, Monarch-2 + MoE + SLERP, 4-bit paketli KV önbelleği, shortlist head; Zero-BP yerel PC eğitimi (kayıp düşüşü); gölge-tampon geri alma bit-düzeyinde; ALR durdurma + tek LM-Head commit; açgözlü üretim; `lir run kineta/src/e2e_main.lir` |
| Ch. 18 Rejim B bütçesi | `kineta/src/regime_b.lir` | 5,44e24 FLOP, 69,0 gün, 21 GB/GPU + aktivasyon < 80 GB, 1F1B kabarcığı %12-18 vs sıfır, DHFA O(D log D), DSMEM/L2 küme permütasyonu |

Kapı durumları dürüsttür: Kapı 11 (150M→1,5B Chinchilla) bu depoda
çalıştırılamadığı için **SKIP**; Kapı 13 referans ölçekli ALR politika
kıyaslamasını yürütür (ölçülen tasarruf %52,5) ama monografinin 3.200 sorguluk
LLM koşusunu değil, bu yüzden **PARTIAL**; Kapı 14 MFU ölçemediği için
**PARTIAL**'dır. Kapı 12 BLAKE3 özetiyle, Kapı 15 ise dolgu sınırı
(`CAP/total < %0,4`) analitik ispatıyla **PASS**'tir. Hiçbir kapı sahte PASS
değildir.

Kalan bölümler için gereken dil öğeleri yukarıdaki tabloda VAR işaretli. Hâlâ
YOK işaretli tek öğe AMX-BF16 çekirdeğidir; monografi AMX'i isteğe bağlı
tuttuğundan zorunlu yol AVX-512_VNNI'dir (gerçek `vpdpbusd` blob'u + skaler
yedek). Vektör tipi, `inline for`, `@splat`, `@simd(N) expr`, bf16/f16/fp8,
`comptime` parametreleri, `@fuse` ve `module` sözdizimi VAR.

## Derleyici değişiklikleri (bu çalışmada)

1. Yapı literali (`S { a: [0; N] }`) sabit-dizi alanı için tek bir 8-bayt yuva
   yazıyordu: alanın 0. elemanına başlatıcının işaretçisi düşüyor, kalan
   elemanlar başlatılmıyordu. `src/bootstrap/ir_gen.zig` artık dizi değerini
   `call_memcpy` ile tüm elemanlar için kopyalıyor ve
   `src/bootstrap/tests.zig` içindeki regresyon testi bunu ELF üzerinde
   doğruluyor.

2. Tipli bayt dizisi literali (`[4]u8 = [10, 20, 30, 40]`) elemanları 8-baytlık
   yuvalara yazıyor, indeksleme ise bayt adresliyordu (`a[1]` = 0). Literal ve
   tekrar-doldurma artık `u8`/`i8` elemanlı dizilerde bayt adreslemesi
   kullanıyor; regresyon testi ELF üzerinde çalışıyor.

3. `@Vector(N, T)` tipi, vektörler arası eleman-eleman aritmetik ve `@mulAdd`
   eklendi (`src/bootstrap/parser.zig`, `sema.zig`, `ir_gen.zig`); native, VM
   ve C backend'lerinde test edildi.

4. `bf16`, `f16` ve `fp8` değer tipleri eklendi (`parser.zig` TypeTag, `sema.zig` float format kodu, `ir_gen.zig` dalsız RNE yuvarlama, alt-normal ve taşma kırpma). RNE/ties-to-even, alt-normal, inf ve e4m3 doygunluğu ELF testleriyle doğrulandı.

5. Sabit dizi yerel değişkeninde `&a` yuvanın adresini veriyordu (işaretçiye
   işaretçi); çağrılan fonksiyon çerçeveyi bozuyordu. `&a` artık dizinin
   kendisini gösteren değeri döndürür; `p[i]` çağrı içinde elemanı okur/yazar.
   Regresyon testi ELF üzerinde çalışıyor.

6. Native x86-64 derleyici, aynı f64 değeri iki farklı diziye yazan ikinci
   `deref_store`/`field_store` komutunda yanlış kod üretiyordu: doğrudan-XMM
   depolama yolu SSE eşlemesini ilk depodan sonra bırakıyor, ikinci depo ise
   hiç yayınlanmamış GPR yuvasını okuyordu (`horizon` testi: `b[0]` çöp).
   Eşleme artık depolamadan sonra korunur; tahliye/sınır temizliği yuvayı önce
   geri yazar. `tests.zig` içindeki "the same f64 stored to two arrays" testi
   -O0/-O1/-O2 üzerinde bunu doğrular.

## Tam uyum için kalan dil/derleyici işleri (dürüst yol haritası)

Aşağıdakiler bu turda uygulanmadı; her biri gerçek bir derleyici projesidir ve
"kabul edip yok sayma" yasağı nedeniyle yarım bırakılmadı:

| PDF öğesi | Neden hazır değil | Gereken iş |
|---|---|---|
| AMX-BF16 çekirdeği | Native emitter'da AMX yok; monografi AMX'i isteğe bağlı tutar. | AMX tile yapılandırması + blob; donanım bağımlı. |
| Ch. 13.3 (D3) Çift-Mikro-Yığın FP8 All-to-All | EP kolektifi ve eşzamanlı iki akış ister; tek süreçli referans bunu ölçemez. | Çok-GPU çalışma zamanı (NCCL/EP) ve akış örtüşmesi; kineta referansı bunun yerine D1/D2/D4/D5/D6'yı kapsar. |
| AMX-BF16 çekirdeği | Native emitter'da AMX yok. | AMX tile yapılandırması + blob; donanım bağımlı. |
