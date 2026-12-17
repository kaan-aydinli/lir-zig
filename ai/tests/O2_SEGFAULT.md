# Tarihsel `-O2` kod üretim hataları

> İlk `learn`/`sqrt` tetikleyicisi, bu temizlikte kaldırılan eski AI modüllerini
> kullanıyordu; aşağıdaki kod parçası artık tek başına derlenebilir bir fixture
> değildir. Bu belge compiler hata sınıflarının tarihsel kaydıdır.

## Özet

`ledger.lir` içindeki `learn` ile `fixed.lir` içindeki `sqrt`, aynı programda
ve bir döngü içinde birlikte kullanıldığında, **`-O2` optimizasyon seviyesinde
segfault** oluşuyor. `-O0`, `-O1` ve `-O3` doğru sonuç veriyor.

Bu hata **`sqrt`'in bit-shift sürümüne geçmeden önce de vardı**; orijinal
Newton sürümüyle de aynı şekilde tekrarlanıyor. Yani bu bir regresyon değil,
önceden beri açık olan bir derleyici hatası.

## En küçük tekrar üretim

```lir
import "../src/ledger.lir"

fn main() -> i64 {
    let b = block_new(256, 256, 8, 1)
    let x = @malloc(256 * 8)
    let t = @malloc(256 * 8)
    var i: i64 = 0
    while i < 256 { @write_u64(@ptr_add(x, i*8), ((i * 7) % 13) as u64) i = i + 1 }
    i = 0
    while i < 256 { @write_u64(@ptr_add(t, i*8), ONE as u64) i = i + 1 }
    forward(b, x)
    let eta = from_int(200)
    var s: i64 = 0
    var acc: i64 = 0
    while s < 3000 {
        acc = sat_add(acc, learn(b, x, t, eta))
        s = s + 1
    }
    printInt((acc >> 16) & 1048575)
    return 0
}
```

## Ölçülen davranış

| seviye | sonuç |
|---|---|
| `-O0` | doğru: `768000` |
| `-O1` | doğru: `768000` |
| `-O2` | **segfault** |
| `-O3` | doğru: `768000` |

## Tetikleyicileri daraltma

Denenen ve hatayı **gizleyen** değişiklikler:

* `sqrt` gövdesini eski Newton sürümüne döndürmek — hata sürüyor, yani
  `sqrt`'in algoritmasına özgü değil.
* `learn` döngüsünü kaldırmak (tek çağrı) — gizliyor.
* `x` içeriğini sabit `1` yapmak — gizliyor (veriye bağımlı görünüyor).
* `block_new` boyutlarını küçültmek (8×8, 64×64, 128×128) — gizliyor.
* `b_train.lir` deseni (3 katman, `forward` de döngü içinde) — gizliyor.

## Geçici çözüm (tarihsel)

Bu eski model iş yükünde `-O2` yerine `-O1` veya `-O3` kullanılmıştı.
`ai/run_tests.py` hâlâ bir fixture'ın `// opt:` ile optimizasyon seviyesini
sabitlemesini destekler; artık bu özel eski iş yüküne bağlı test yoktur.

## Not

Bu bölüm, kaydedildiği tarihteki bir compiler hata raporudur; kaldırılan model
kaynakları nedeniyle eski tetikleyici artık çalıştırılamaz. Aşağıdaki bağımsız
compiler regresyonları kendi mevcut fixture'larıyla izlenir.

---

## İkinci hata: `-O2` yanlış sonuç (segfault değil, sessiz yanlış cevap)

`segfault`'tan daha sinsi: program çalışıyor, **yanlış sayı** basıyor.

### Belirti

```
fn gcd(a: i64, b: i64) -> i64 {
    var x = a
    var y = b
    while y != 0 {
        let t = x % y      // <- mod
        x = y
        y = t
    }
    return x
}
```

| | `gcd(24, 18)` |
|---|---|
| `-O0` / `-O1` | **6** (doğru) |
| `-O2` | **18** (yanlış) |

`-O1`'in IR'ı doğru sırayı verir:

```
B2: v10 = mod v14, v15 ; v14 = copy v15 ; v15 = copy v10
```

`-O2`'de `mod` vreg'i yeniden adlandırılıyor ve okuma gövdeden önce yapılıyor.

### Kök neden

`kor/opt.zig` → `isPureHeaderOp()` listesinde `.@"mod"` ve `.umod` vardı. Bu
liste **loop rotasyonunun** (`rotateLoops`) koşul bloğunu klonlarken hangi
op'ları taşıyabileceğini belirler. `mod` gerçek iş yapan bir bölme olduğu
hâlde listede olduğu için döngü gövdesinden koşul bloğuna taşınıyor ve aynı
vreg yeniden tanımlanıyordu.

### Düzeltme

`.@"mod"` / `.umod` listeden çıkarıldı. Regresyon testi:
`ai/tests/13_mod_order.lir` (üç backend'de de koşar).

### Hız etkisi: YOK (ölçüldü, sonra çürütüldü)

İki ayrı ölçümde `05_collatz` 1.36x ve 11 iş yükü toplamı 1.07x çıktı.
Bu **tekrarlanmadı**: aynı iki derleyiciyle 15 dönüşümlü tur atıldığında

| iş yükü | önce | sonra | oran | kazanan |
|---|---:|---:|---:|:--:|
| `05_collatz` (200k başlangıç) | 131.8 ms | 131.9 ms | **1.00x** | 7/15 |
| `05_collatz` (1M, tam) | 529.4 ms | 537.3 ms | **0.99x** | 8/21 |

Yani düzeltme yalnızca doğruluk getiriyor; hız iddiası geçersiz. Önceki
1.36x, makinenin o an sakin olmasından kaynaklanan ölçüm hatasıydı.

### AÇIK KALAN

`while a and b` koşulunu doğrudan hedef bloklara dallandıran ayrı bir
değişiklik (`ir_gen.zig`) bu hatayı **tetikliyor**: tek başına güvenli,
tek başına `mod` düzeltmesi de güvenli, ama ikisi birlikte `gcd`'yi yine
bozuyor. Kök neden bulunamadı; o değişiklik **alınmadı**. `kor/opt.zig`'in
global copy-propagation'ı tanımdan önceki kullanımları yeniden
yazabildiği için blok sırasına duyarlı olduğu düşünülüyor.

---

## Üçüncü native `-O2` miscompile: branch sonrasında da kullanılan maskeli değer

IEEE-754 `1.0` bit-pattern reprosunda exponent maskesi `0x7ff` ile
alınıyor. Maskeli değer hem `== 0` koşulunda hem de `else` kolundaki
`exponent - 1023` hesabında kullanılıyor. Önceki native çıktılar:

| optimizasyon | çıktı |
|---|---|
| `-O0` / `-O1` | `0` |
| `-O2` | `-1022` |

### Kök neden ve düzeltme

`src/bootstrap/kor/native.zig::allocRegsForFn` bitwise-and + zero-compare +
branch/select şekli görülünce iki ara vreg'in canlı aralıklarını koşulsuz
bastırıyordu. Emit aşaması bu fusion'ı yalnızca ara değerlerin son
kullanımlarında yapabiliyor; maskeli değer sonraki branch kolunda da
kullanıldığından emit fallback yoluna düşüyor, fakat allocator vreg'i zaten
ayırmamış olduğundan fallback sıfır home değerini okuyor.

Canlı aralıklar artık yalnızca her iki ara değerin de tek bir toplam kullanımı
olduğunda bastırılıyor. Bu aynı zamanda emitter'ın fusion koşuluyla liveness
kararını eşleştiriyor. Regresyonlar:

* `ai/tests/24_o2_bitmask_branch.lir` + `.expected`
* `src/bootstrap/tests.zig`, native `-O0/-O1/-O2` parity testi

Düzeltme sonrasında minimal reproducer ve
`ai/tests/24_o2_bitmask_branch.lir` testi native `-O0/-O1/-O2` seviyelerinin
her birinde `0` üretiyor. Bu, yalnızca bu
**belirli** sessiz miscompile'ı giderir; ayrı `learn`/`sqrt` raporunu veya
yukarıdaki açık `gcd` etkileşimini çözmez. Hızlanma iddiası yoktur.

---

## Dördüncü native `-O2` miscompile: döngüde yinelenen f64 store

Kaldırılan mimariye özgü fixture'daki finite-difference kontrolü `-O0/-O1`'de
`grad_maxabs=0.000000001`, native `-O2`'de ise `grad_maxabs=0.125009021`
veriyordu. VM aynı kaynakta doğru sonucu veriyor; `LIR_NO_FP_XMM=1` ile native
`-O2` de doğru oldu. Bu bayrak yalnızca teşhis amacıyla kullanıldı. Mimariye
bağımlılığı kaldırılmış loop-store regresyon fixture'ı artık
`ai/tests/69_f64_loop_store_gradients.lir` konumundadır; aynı eski model metriği
olarak yorumlanmamalıdır.

`analyzeFpCache` bir f64 değerinin son *statik* okuyucusu memory store ise
GPR-home write-through'ını atlayıp doğrudan SSE-register store seçebiliyordu.
Store bir döngü içinde olduğunda tek bir IR okuyucusu çalışma anında her
iterasyonda yürütülür; başka blokta tanımlanan cached değer ise sonraki
iterasyonlarda SSE register yeniden kullanıldığında artık geçerli olmayabilir.
Düzeltme, döngü bloklarını tespit edip bu döngü içindeki cross-block
last-use-store optimizasyonunu kapatıyor; aynı blokta üretilen ve saklanan
ara değerler için hızlı yol korunuyor.

Düzeltme sonrasındaki tarihsel ölçümde eski fixture native `-O0/-O1/-O2`
seviyelerinde beklenen çıktıyı verdi; o tarihte `python3 ai/run_tests.py`
**107/107** geçti. Mevcut, mimariden bağımsız fixture ayrı bir testtir.
Bu değişiklik için hızlanma iddiası yapılmıyor.
