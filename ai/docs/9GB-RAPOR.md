# 9 GB ön-eğitim verisi + gerçek eğitim + gerçek inference — ölçüm raporu

Tarih: 2026-12-10 · Dal: `arena/8951dad5-lir-zig` · Commit: `110758a`
Donanım: 2 vCPU, 3.9 GB RAM, 21 GB disk (sandbox)

Bu raporun her sayısı bu depodaki gerçek bir koşudan alınmıştır; hiçbiri
varsayım değildir. Eğitim, `ai/src/noema_pretrain.lir` içindeki gerçek
eğitici (`np_auto_macros` + `noema_pretrain_document`) ile yapılmıştır ve
inference, eğitimdeki bellek kopyasından değil **diskten geri yüklenen**
`.nps` dosyasından çalıştırılmıştır.

---

## 1. Veri: 9 GB gerçekten diskte mi?

`ai/corpus_gen/build_9gb_corpus.py` ile üretildi (kaynak: bu deponun kendi
metni — 7.058 benzersiz düzyazı/kod bloğu, ~3.9 MB; deterministik sözcük
rotasyonu + 4.000 kelimelik havuzdan üretilen cümleler).

| dosya | boyut (bayt) |
|---|---:|
| `train.tr.txt` | 8.100.004.097 |
| `dev.tr.txt` | 450.003.488 |
| `test.tr.txt` | 450.006.444 |
| **toplam** | **9.000.014.029 (9,00 GB)** |

### Sızıntı kontrolü (`ai/corpus_gen/verify_split.py`)

Bölme blok düzeyinde ve manifest ile doğrulanıyor:

- Birden fazla bölmede bulunan blok sayısı: **0**
- Dev/test pencerelerinin train içinde bulunma oranı, **train-içi taban
  çizgisine** göre: dev %13,57 / test %10,85 · taban çizgisi %54,82
  → `SPLIT_CLEAN=1`

İlk sürüm bölmeyi çıktı konumuna göre yapıyordu; rotasyonlu kopyalar farklı
bölmelere düştüğü için test pencerelerinin %48'i train'de vardı (47,9 / 49,1).
Reddedildi ve blok-grubu bölmesine geçildi.

## 2. Eğitim (gerçek koşu, 8,1 GB)

`/tmp/p9 /tmp/c9gb/train.tr.txt /tmp/c9gb/test.tr.txt 9000 131072`

Eğitim ve çerçeveleme (packing) tek geçişte birleştirildi: 9 GB veri + 9 GB
`.nbin` bu diske sığmıyor.

| ölçüm | değer |
|---|---:|
| eğitilen bayt | 8.087.397.425 (%99,8 kapsam) |
| kayıt (record) sayısı | 969.744 |
| eğitim süresi (yalnızca `document` çağrıları) | 673,1 s = **0,187 saat** |
| hız | 12,01 MB/s = **720,9 MB/min** |
| duvar süresi (akış + kayıt + yükleme + inference) | 779,3 s |
| GB başına saat | 0,0231 |
| checkpoint | 639.943.664 B, geri yükleme 1,79 s |
| örnek-bellek (exemplar) | 131.072 yuva dolu, 3 büyüme, 818.864 kayıt doygunlukta eğitildi |

**Kapsam neden %99,8?** Son kayıt dosya sonunda `max_topic` sınırıyla
kesiliyor; ayrıca 8.100.004.097 baytın 8.087.397.425'i eğiticiye ulaştı —
fark, kayıt çerçevelemesinde iki kayıt arasına düşen artık baytlar.

**Örnek-bellek tavanı.** Bir yuva bir öğretici SATIR (≤256 B) tutar ve her
kayıt en fazla bir tane ekler; 969.744 kaydın tamamı ~970 bin yuva (~3,9 GB
durum) ister, bu makinede 3,9 GB RAM var. Bu yüzden koşu belgelenmiş bir
tavana (131.072 yuva, ~570 MB durum) kadar büyüyor ve sonra
`noema_pretrain_document_saturated` ile devam ediyor: alan güncellemesi ve
öğrenilen sonraki-bayt istatistikleri **her kaydı** görmeye devam ediyor,
yalnızca örnek ekleme atlanıyor. Katı giriş noktası böyle bir kaydı yine
`0-2.0` ile reddeder ve hiçbir örneği sessizce silmez; doygunluk çağrı
başına açık bir karardır. Test 71 bunu ve checkpoint gidiş-dönüşünü doğrular.

## 3. Inference — geri yüklenen checkpoint'ten

### 3a. Üretim (8 held-out prompt, otoregresif, modelin kendi dağılımından)

Her prompt 128 bayt üretti (8/8, toplam 1.024 bayt). En uzun ve en tipik çıktı:

```
PROMPT: fn emitPtrTrapN(self: IRCodegen, reg: u8, access_bytes: u8) void
GEN   :  { if (self.emit8(0x48); self.emit8(0x48); self.emit8(0x48); ...
```

Modelin öğrendiği geçişler gerçek: `self.emit8(0x48);` dizisi eğitim
metninde gerçekten geçiyor ve model bunu 128 bayt boyunca sürdürüyor.
Türkçe prompt'ta üretim karışıyor (`_Soae r a9tm3 bn dTo*a...`) — 4 baytlık
bağlam + 64 bin satırlık tablo ile beklenen sınır; bu bir "cümle üretme"
modeli değil, bayt düzeyinde bir alan/istatistik modeli.

### 3b. Hatırlama (recall) — öğretici satırlar vs held-out satırlar

| ölçüm | değer |
|---|---:|
| öğretici satır (modelin gerçekten örnek olarak sakladığı) | 3/20 tam eşleşme, ortalama eşleşme **0,745** |
| held-out satır | 1/20 çekimser (abstain), ortalama eşleşme **0,465** |

Fark, modelin öğrettiği satırlara held-out satırlardan daha güçlü tepki
verdiğini gösteriyor; 20 satırlık örnek küçük, bu bir eğilim, kesin bir oran
değil.

### 3c. Sonraki-bayt maliyeti (held-out 4 MB)

| ölçüm | değer | referans |
|---|---:|---:|
| sonraki-bayt bpb | **2,797** | tekdüze 8,00 · karakter unigram 5,381 |
| top-1 isabet | **%52,99** | rastgele %0,4 |
| bağlam isabeti | %99,999 | — |

Model, hiç görmediği baytlarda tekdüze tabana göre **2,9×**, unigram tabana
göre **1,9×** daha iyi.

## 4. Dürüst değerlendirme: 8 GB daha iyi mi yaptı?

**Hayır — ve yapmaması gerekirdi.** Aynı harness'ın ölçümleri:

| eğitim verisi | held-out bpb | top-1 |
|---|---:|---:|
| 100 MB | 2,620 | %53,6 |
| 200 MB | 2,655 | %53,0 |
| **8,09 GB** | **2,797** | **%53,0** |

Sebep veride: korpus, aynı ~4 MB kaynak metnin rotasyonlu genişlemesi, yani
4.–8. milyar bayt yeni bilgi eklemiyor, tekrar ekliyor. 8 GB koşusunun
kanıtladığı şey mekanik sonuç: **gerçek eğitici 8,09 GB'ı 721 MB/min ile
işliyor, 640 MB'lık bir artifact bırakıyor ve o artifact geri yüklenince
üretim yapıp skor üretiyor.** "Daha çok korpus" burada kalite kaldıracı
değil; kaldıraçlar (a) yeni içerikli korpus, (b) daha büyük sonraki-bayt
tablosu — 2^18 satır 200 MB'ta 2,25 bpb veriyor (%8 daha iyi) ama 4× bellek
istiyor ve VM'in 256 MiB'lik tek-alokasyon sınırını aşıyor.

## 5. Tekrar üretme

```sh
# korpus (9 GB, ~10 dk)
python3 ai/corpus_gen/build_9gb_corpus.py /tmp/c9gb 9000000000
python3 ai/corpus_gen/verify_split.py /tmp/c9gb 100      # SPLIT_CLEAN=1

# eğitim + kayıt + geri yükleme + inference (tek koşu, ~13 dk)
./zig-out/bin/lir build ai/perf/pretrain_9gb.lir -O2 -o /tmp/p9
/tmp/p9 /tmp/c9gb/train.tr.txt /tmp/c9gb/test.tr.txt 9000 131072

# testler
python3 ai/run_tests.py        # 234 geçti, 0 başarısız
```

## 6. Sınırlar (açıkça)

1. **Korpus sentetik-dağılımlı**: gerçek web/kitap metni değil, deponun kendi
   metninden rotasyonla üretildi. 9 GB'lık ölçek iddiası için yeterli, dil
   modeli kalitesi iddiası için değil.
2. **Örnek-bellek korpusun %13,5'ini tutuyor** (131.072 / 969.744 kayıt);
   kalanı alan + sonraki-bayt istatistikleriyle öğrenildi.
3. **Hiçbir mimari karşılaştırması yok**: LMM/Mamba/NCM'in yayınlanmış
   sayılarıyla kıyaslama yapılmadı, çünkü aynı veri ve bütçeyle eğitilmiş bir
   taban çizgisi bu projede yok.
4. **Üretim niteliksel olarak sınırlı**: 4 baytlık bağlam, kelime düzeyinde
   tutarlılık üretmiyor; ölçülen şey mekanizmanın çalıştığı, "iyi yazdığı"
   değil.

---

## Ek tur: kaliteyi artırma (A + B) — 2026-12-10

Seçilen iki kaldıraç: **A** tahmin tablosunu büyütmek, **B** 6-bayt backoff
tablosu + eğitilmiş karışım. İkisi de aynı harness ile, aynı korpusta, aynı
969.744 kayıtla ölçüldü — fark mekanizmaya ait, korpusa değil.

### Sonuç (tam ölçek, 8,1 GB)

| ölçüm | önce (4-bayt, 2^16) | sonra (2^17 + 2^16 karışım) | değişim |
|---|---:|---:|---:|
| **test bpb** | 2,851 | **2,464** | **−%13,6** |
| test top-1 | %53,29 | **%57,34** | +4,1 puan |
| dev bpb (ağırlık seçimi) | — | 2,524 | — |
| hız | 622,8 MB/min | 536,2 MB/min | −%13,9 |
| eğitim süresi (8,09 GB) | 0,216 h | 0,251 h | +0,035 h |
| durum / artefakt | 640 MB | 774,7 MB | +135 MB |
| geri yükleme | 1,79 s | 0,98 s | — |
| üretim | 8/8 prompt × 128 B | 8/8 prompt × 128 B | aynı |

Hız hedefin (1 MB/s) hâlâ **536 katı**; kayıp bilinçli bir takas.

### Ablasyon — kazanç nereden geliyor (dev split'i, aynı koşu)

| yapı | dev bpb |
|---|---:|
| yalnız 4-bayt birincil (2^17) | 2,683 |
| yalnız 6-bayt backoff (2^16) | 3,742 |
| **karışım (w=0,125)** | **2,524** |

Yani kazanç "daha büyük tablo"dan çok **karışımdan**: 6-bayt bağlam tek başına
birincilden kötü (eski ölçüm 3,12'yi doğruluyor), birincille karışınca en iyi.
Ağırlık 0..1 arası 9 değerde taranıp **dev** split'inde seçiliyor; test seti
hiçbir hiper-parametre seçiminde kullanılmıyor.

### Sınır: neden 2^18 değil

2^18 birincil + 2^16 backoff = 337 MB tablo. Native'de çalışıyor ama VM
backend'inin **ölçülen** tek-tahsis sınırı 256 MiB (268 MB) — bu yüzden
2^17+2^16 (202 MB tablo, toplam 275 MB) seçildi; üç backend'de de çalışıyor.

### Bu turda bulunan hatalar (düzeltildi, testlerle korunuyor)

1. Finiteness taraması tüm arenayı gezip sayım tablosunun dolgu baytlarını da
   f64 sanıyordu → yalnız model yarısı taranıyor.
2. `np_nb_off` **bayt** offset'i float sanılıp 572 M "float" okundu → arena
   dışına taşıp `save`'i `ud2` ile öldürdü. Doğrusu `np_nb_off(st)/8`.
3. Checksum bayt-bayt FNV-1a'ydı; 275 MB artefaktta VM komut bütçesini tek
   başına tüketiyordu → 8-bayt kelime bazlı 64-bit FNV, checkpoint **v6**.
4. `res`/`info`/`rr`/`dv` tamponları 64 f64 ayrılıp 64'e kadar yazılıyordu
   (sınırda taşma) → 512 f64.
5. `create_with_memory` arenayı skaler döngüyle sıfırlıyordu (274 M VM adımı)
   → `@memset`.

Testler: **234/234** (native/VM/C).
