# MikroErken — Bağırsak Metagenomi ile Erken Hastalık Risk Atlası

> **Önemli Bilimsel Not:** **MikroErken**, yayımlanmış gerçek insan dışkı shotgun metagenomik verileri üzerinde makine öğrenmesi ve bakteriyel genetik analiz yöntemlerini öğrenmek ve göstermek için hazırlanmış **açık kaynaklı bir araştırma ve eğitim platformudur**. **Klinik tanı veya tedavi aracı değildir**; gerçek tıbbi kararlarda hekim değerlendirmesi ve standart tarama yöntemleri (kolonoskopi, HbA1c, görüntüleme) esas alınır.

🌐 **Canlı Platform:** https://sefayilmaz-bio.github.io/mikroerken/

---

## Ne Yapar?

MikroErken, bağırsak mikrobiyotasındaki **tür bolluğu (CLR)** ve **288.347 gerçek NCBI RefSeq bakteriyel suş marker geni** verilerini kullanarak dört hastalıkta (Kolorektal Kanser, Tip 2 Diyabet, Karaciğer Sirozu ve İnflamatuar Bağırsak Hastalığı) erken evre ve henüz belirginleşmemiş (pre-klinik) risk sinyallerini sıfır veri sızıntısıyla analiz eder.

### 5 Modüllü Çok-Görünümlü Çalışma Alanı
1. **Kohort Atlası & Erken Evre:** Gerçek bireysel risk skoru dağılımlarıyla pre-kanser **Adenomlar**, **Pre-Diyabet (IGT)**, **Erken Evre I/II CRC (+FOBT karşılaştırması)** ve **Erken Kompanse Child-Pugh A Siroz** bulguları.
2. **Canlı Risk Laboratuvarı:** Python'da eğitilen L2 Lojistik Regresyon ağırlıklarını tarayıcıda birebir çalıştırır (`js/ml_runtime.js`). 16 gerçek anonimleştirilmiş kohort örneği (kör test modu dahil), özel **MetaPhlAn TSV/CSV yükleme**, bakteri bazlı **log-odds şelale grafiği** ve interaktif **"Ya Şöyle Olsaydı?"** kaydırıcıları içerir.
3. **Bakteriyel Genetik İmzalar:** Doğrulanmış 8 fonksiyonel bakteriyel operon (`but/buk`, `fadA/fap2`, `bft`, `baiA–I`, `cutC/D`, `clbA–S` *pks*, Oral-Bağırsak İstilası, Müsin `GH`) ile hastalıklar arasındaki mekanistik ağ ve en anlamlı gerçek **NCBI RefSeq marker genleri** tablosu.
4. **Doğrulama & Karıştırıcı Denetimi:** Örneklem-dışı (OOF) ROC ve kalibrasyon eğrileri, ülkeler arası **Çin ↔ İsveç T2D transfer testi** ve doğrudan gerçek veride ölçülmüş iki kritik karıştırıcı denetimi:
   - **İlaç Karıştırıcısı (Metformin, PMID 26633628):** İsveç WT2D'de Metformin kullananlarda AUC `0.879` iken ilaçsız (naive) T2D'de `0.712`.
   - **Coğrafya & Örtüşme Denetimi (IBD, PMID 24997787):** Danimarka kontrolleri + İspanya vakaları birleştirildiğinde yapay olarak `0.936` olan AUC, ülke kontrolü yapıldığında (yalnızca İspanya tekil bireyleri) gerçek biyolojik düzey olan `0.760`'a inmektedir; Nielsen ile örtüşen `71/110` MetaHIT bireyi sızıntıyı önlemek için hariç tutulmuştur.
5. **Yöntem, Kaynaklar & İndir:** Sıfır sızıntılı 4 aşamalı protokol, NCBI E-utilities ile canlı doğrulanmış **16 PubMed PMID** ve tek tıkla `JSON/CSV` indirme.

---

## Gerçek Veri Doğrulama Özeti (Tekrarlanabilir Çıktı)

Tüm metrikler `SegataLab/metaml` (Pasolli ve ark., *PLoS Comput Biol* 2016, `PMID 27400279`) ham dosyaları üzerinde tekil birey deduplikasyonu ve **3×5 tekrarlı iç içe çapraz doğrulama** (nested CV) ile üretilmiştir:

| Hastalık & Kohort | PMID | Tekil N (Vaka/Kontrol) | Track A: Tür CLR OOF AUC [95% CI] | Track B: 288.347 RefSeq Gen AUC [95% CI] | Erken Evre / Harici Doğrulama Bulgusu |
|---|---|---:|---:|---:|---|
| **CRC** · Zeller 2014 (Fransa) | `25432777` | 95 (48/47) + 39 adenom | **0.820** [0.720–0.908] | **0.762** [0.657–0.859] | Evre I/II (`n=21`): Mikrobiyom `0.795` vs FOBT `0.764` vs **Birleşik `0.920`**; Büyük Adenom `0.684` (`p=0.0435`), Küçük Adenom `0.661` (`p=0.0232`) |
| **T2D** · Qin 2012 (Çin) | `23023125` | 344 (170/174) | **0.717** [0.664–0.771] | **0.673** [0.616–0.726] | Harici Çin→İsveç T2D `0.655`; Çin→İsveç Pre-Diyabet IGT (`n=49`) `0.651` |
| **T2D** · Karlsson 2013 (İsveç WT2D) | `23719380` | 96 (53/43) + 49 IGT | **0.775** [0.680–0.859] | **0.679** [0.565–0.779] | Pre-Diyabet IGT (`n=49`): `0.729` (`p=0.0002`); Metformin (`n=20`) `0.879` vs İlaçsız (`n=33`) `0.712` |
| **Karaciğer Sirozu** · Qin 2014 (Çin) | `25079328` | 232 (118/114) | **0.959** [0.928–0.983] | **0.914** [0.873–0.947] | Keşif (`n=178`)→Doğrulama (`n=54`): **`0.957`**; Erken Child-Pugh A (`n=40`) **`0.930`** vs B/C (`n=78`) `0.973` |
| **IBD** · Nielsen 2014 (İspanya-İçi) | `24997787` | 141 (82/59) | **0.760** [0.679–0.834] | **0.696** [0.606–0.776] | Ülke-kontrollü İspanya-içi model (Karışmış Danimarka+İspanya `0.936`); Sağlıklı Akrabalar vs Kontrol `0.702` |

---

## Yerel Kurulum ve Sıfırdan Yeniden Üretme

```bash
pip install -r requirements.txt
python pipeline/train_microbiome_models.py
```

Betik, `SegataLab/metaml` ham `.bz2` dosyalarını otomatik indirir, tekil bireyleri ayıklar, sıfır sızıntılı Track A (CLR Tür) ve Track B (288.347 RefSeq Marker Gen) modellerini eğitir ve web uygulamasının kullandığı `data/model_bundle.json`, `data/validation_summary.csv` ile `data/top_bacterial_markers.csv` dosyalarını yeniden üretir.

Yerel önizleme için:
```bash
python -m http.server 8000
```
Tarayıcıda `http://localhost:8000` adresini açabilirsiniz (ek bir build veya Node.js adımı gerekmez).

---

## Telif Hakkı ve Lisans

© 2026 **Sefa Yılmaz** (`@sefayilmaz-bio`) — **Tüm Hakları Saklıdır (All Rights Reserved)**.  
Bu depodaki özgün kaynak kodları, arayüz ve analiz betikleri inceleme amaçlı herkese açıktır; yazılı izin olmadan kopyalanamaz, dağıtılamaz veya ticari kullanılamaz. Ayrıntılar ve üçüncü taraf veri seti atıfları için [LICENSE](LICENSE) dosyasına bakınız.

