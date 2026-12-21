# İş parçacığı başına işaretçi denetim önbelleği (TLS) - tasarım

## Sorun (ölçülmüş)

Native runtime'ın 4 girişli chunk önbelleği (`DATA_VADDR+0xC0..0xF8`) süreç
genelindedir. Çok iş parçacıklı kodda girişler birbirini ezer; her erişim
`__lir_chk_ptr_n` doğrulayıcısına düşer. Ölçüm: 4 iş parçacığıyla 4M elemanlık
toplam 45,4 ms - tek iş parçacığının (6,7 ms) 6,8 katı yavaş. Döngüdeki
işaretçi alanları yerelleştirilip her iş parçacığı tek chunk'a indirildiğinde
aynı ölçüm 1,35 kat hızlanmaya dönüyor. Kök neden budur.

## Hedef

Her iş parçacığı kendi 4 girişli önbelleğine sahip olsun; donanım/ABI değişmesin,
tek iş parçacıklı davranış bit düzeyinde aynı kalsın.

## Tasarım

- TLS bloğu 256 bayt: `+0x00` = bloğun kendi adresi (indireksiyon için),
  `+0xC0..0xF8` = mevcut chunk önbellek girişleri (düzen ve anlam aynı).
- Ana iş parçacığı: program başlangıcında blok slab'dan ayrılır,
  `arch_prctl(ARCH_SET_FS=0x1002, blok)` (syscall 158) ile `fs` kurulur.
- Her yeni iş parçacığı: `@thread_create` yolu blok'u ayırır (ya da thread
  yığınının üstündeki 256 baytlık alandan verir), işaretçiyi child yığınına
  koyar; child trampoleni `call` öncesi `arch_prctl` ile kendi `fs`'ini kurar.
  `clone` bayraklarına `CLONE_SETTLS` gerekmez; fs child içinde ayarlanır.
- Kod üretimi: önbelleğe dokunan tüm yerler `fs:` segmentli hale gelir:
  - `emitPtrTrapN`: 2 hızlı yol karşılaştırması (`fs:[0xC0]`, `fs:[0xC8]`).
  - `emitPtrColdBody`: 3 ek giriş x 2 karşılaştırma (`fs:[0xD0..0xF8]`).
  - doğrulayıcı kurulumu: `mov rax, fs:[0]` ile taban alınır; mevcut
    `[rax+0xC0]` dışa aktarımları değişmez (FIFO kaydırma aynı kalır).
  - başlangıç ilklendirmesi: düşük sınırlar `-1`, yüksek sınırlar `0`.
  - `@thread_create` içindeki eski "e0'ı geçersiz kıl" yazımı kaldırılır
    (artık her thread'in kendi önbelleği var).
- `is_multithreaded` bayrağı: `emitCheckPtrSpanCachedRegs` (vektör span yolu)
  hâlâ çok iş parçacıklı modda bu hızlı yolu atlar; TLS ile bu kapı da
  kaldırılabilir, ancak ilk uygulamada davranış değişikliğini sınırlamak için
  korunur.

## Ek ölçümler (aynı gün, bit-exact optimizer ile)

| İş parçacığı | Eğitim hızı |
|---|---|
| 1 (sıralı) | ~920 adım/sn (referans) |
| 2 (`@thread_create`) | 190,5 adım/sn |
| 4 (`@thread_create`) | 322,1 adım/sn |

2 iş parçacığı 4'ten de yavaş: maliyet yalnız paylaşılan önbellek çekişmesi
değil, iş parçacığı açma/kapatma (clone + 68 KB yığın mmap/mprotect + zamanlayıcı
gecikmesi) ve erişim denetimi yoludur. TLS tasarımı önbellek çekişmesini
çözer; yığın maliyeti için ayrıca yeniden kullanılabilir iş parçacığı havuzu
gerekir (kalıcı worker'lar + atomik iş kuyruğu).

## Doğrulama planı

1. `zig build test` - 260 derleyici testi (5 bilinen vektörleştirme hatası
   dışında) geçmeli.
2. `thrsum` mikrobenchmark'ı: 4 iş parçacığı tek iş parçacığının en az ~2 katı
   hızlı olmalı (şu an 6,8 kat yavaş; tek chunk durumunda 1,35 kat hızlı).
3. 4 iş parçacıklı optimizer: `pretrain_tests.lir` 60/60 ve kontrol noktası
   özeti `55e6ef96…` birebir aynı kalmalı (SplitMix64 sayaç tabanlı olduğu
   için bit-exact mümkün).
4. `lir test kineta`, `e2e_tests`, `pretrain_tests`, `verify`, ABI.

## Riskler

- Bellek güvenliği çekirdeğinde değişiklik; yanlış olursa sessiz bozulma.
- `fs` kullanımı: runtime'da başka TLS kullanılmıyor, çakışma yok.
- `arch_prctl` başlangıç sırasında-data sayfası hazır olduktan sonra çağrılmalı.
- Thread trampoleninin değişmesi tüm thread testlerini etkiler.

## Durum

Tasarım tamamlandı; uygulama ayrı ve kesintisiz bir oturum gerektirir. Bu
oturumda uygulanmadı çünkü yarım kalmış bir TLS değişikliği native backend'i
bozabilir; mevcut güvenilir yol (süreç paralelliği) korunuyor.
