# Örnek ön-eğitim veri seti

`kineta/src/pretrain_main.lir` / `pretrain_driver.lir` akışını denemek için
küçük, çok dilli (Türkçe + İngilizce + kod/teknik metin) örnek derlem.

| Dosya | İçerik | Ham boyut | KTS v1 boyut | BLAKE3 (KTS dosya özeti) |
|---|---|---|---|---|
| `sample_pretrain.txt` | Eğitim metni (ham UTF-8) | 8817 bayt | 17730 bayt | `c4b7f494fbe6e6f79d65a4d409c89ea0b0477fe1d77045117a6780b26ce3b415` |
| `sample_pretrain.kts` | Aynı metnin KTS v1 token akışı | — | 17730 bayt | aynı özet dosyanın son 32 baytıdır |
| `sample_pretrain_val.txt` | Hold-out doğrulama metni | 1198 bayt | 2492 bayt | `668dafbb582029ef97dc21cac4e3d8e11b3213ab3f319aae48680b178636765e` |
| `sample_pretrain_val.kts` | Doğrulama metninin KTS v1 token akışı | — | 2492 bayt | aynı özet dosyanın son 32 baytıdır |

Biçim: ham metin baytları KFT bayt geri dönüşüyle (`token = 9 + bayt`)
u16 LE token'lara çevrilir; KTS v1 başlık + token'lar + BLAKE3 dosya özeti
olarak paketlenir. Tam ofsetler ve doğrulama kuralları
[`docs/PRETRAINING.md`](../../docs/PRETRAINING.md) içindedir. `pretrain_io.lir`
yerel native backend'de `@open/@read/@write/@stat` ile hem ham `.txt` hem
`.kts` dosyasını doğrudan okuyup düz `*i64` yuvalara çözer:

```sh
lir run kineta/src/pretrain_main.lir -- file-info kineta/data/sample_pretrain.kts
lir run kineta/src/pretrain_main.lir -- convert kineta/data/sample_pretrain.txt /tmp/opencode/sample.kts
lir run kineta/src/pretrain_main.lir -- train-file kineta/data/sample_pretrain.txt 20 /tmp/opencode/sample_ckpt
```

## Yeniden üretme

```sh
python3 kineta/data/make_kts.py
# veya tek dosya:
python3 kineta/data/make_kts.py kineta/data/sample_pretrain.txt
```

Script, ham baytları `kineta/src/pretrain_kts_tool.lir`'e argüman olarak
geçirir; şifreleme/özet projenin kendi düz-Lir KTS + BLAKE3 koduyla yapılır.
`LIR` ortam değişkeni ile `lir` ikilisinin yolu değiştirilebilir (varsayılan:
`zig-out/bin/lir`).

## Örnek kullanım (host tarafı)

```python
from pathlib import Path
raw = Path("kineta/data/sample_pretrain.txt").read_bytes()
kts = Path("kineta/data/sample_pretrain.kts").read_bytes()
assert kts[:8] == b"KTSv01\0\0"
n = int.from_bytes(kts[16:24], "little")  # 8817 token
# Lir tarafında: kts_decode(buf, len, slots, n) -> düz *i64 token yuvaları
```
