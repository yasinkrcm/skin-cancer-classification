# densenet121 · test

Checkpoint: `/Users/yasinkaracam/Documents/Projects/Derin Öğrenme /output/train/densenet121_20261209T182622_404694Z/best.pt`

# Cilt Lezyonu Sınıflandırma: Derin Öğrenme Proje Raporu

**Model:** DenseNet121 (ImageNet ön eğitimli, `timm`) · **Veri:** PAD-UFES-20 tarzı cilt lezyonu veri seti (Kaggle `mahdavi1202/skin-cancer`) · **Sınıf sayısı:** 5

> Bu rapor eğitim amaçlıdır. Model çıktıları tıbbi tanı yerine geçmez.

---

## 1. Özet

| | Değer |
|---|---|
| Görev | 5 sınıflı cilt lezyonu sınıflandırma (ACK, BCC, NEV, SCC, SEK) |
| Veri | 2217 görüntü, hasta bazlı %70 / %15 / %15 bölme, sızıntı yok |
| Model | DenseNet121, transfer öğrenme |
| Seçilen epoch | 59 (en yüksek validation macro-F1) |
| **Test accuracy** | **0.757** |
| **Test macro-F1** | **0.702** |
| Test macro ROC-AUC | 0.898 |

DenseNet121 test kümesinde %75.7 accuracy ve 0.702 macro-F1 elde etti. Validation macro-F1 (0.690) ile test macro-F1 (0.702) birbirine yakındır; epoch seçimi validation'a aşırı uyum göstermemiştir. En zayıf sınıf SCC'dir (F1 0.386). Kötü huylu lezyonların (BCC + SCC) iyi huylu (NEV/SEK) sanılma oranı ise yalnızca yaklaşık %4'tür.

---

## 2. Veri seti

### 2.1 Sınıflar ve klinik anlam

| Kod | Ad | Risk grubu | Açıklama |
|---|---|---|---|
| ACK | Aktinik keratoz | Kanser öncesi | Güneş hasarına bağlı; tedavi edilmezse SCC'ye dönüşebilir |
| BCC | Bazal hücreli karsinom | Kötü huylu | En sık cilt kanseri; yavaş büyür, nadiren metastaz yapar |
| SCC | Skuamöz hücreli karsinom | Kötü huylu | İkinci en sık cilt kanseri; BCC'den agresif |
| NEV | Melanositik nevüs (ben) | İyi huylu | Sıradan ben |
| SEK | Seboreik keratoz | İyi huylu | Yaşlılarda sık görülen iyi huylu lezyon |

Ham veride 6 sınıf (2298 görüntü) vardır. **MEL (melanom) sınıfı yalnızca 52 görüntü içerdiği için çalışmadan çıkarılmıştır.** %15'lik val/test payına yaklaşık 8 görüntü düşeceğinden bu sınıf için güvenilir değerlendirme yapılamaz. Kalan 5 sınıfın her birinde en az 184 görüntü vardır.

### 2.2 Sınıf dağılımı (ham veri)

| Sınıf | N | % |
|---|---:|---:|
| BCC | 845 | 36.8 |
| ACK | 730 | 31.8 |
| NEV | 244 | 10.6 |
| SEK | 235 | 10.2 |
| SCC | 192 | 8.4 |
| MEL (dışlandı) | 52 | 2.3 |

Dengesizlik oranı 16.2× (MEL dahil). MEL çıkarıldığında en büyük/en küçük sınıf oranı yaklaşık 4.4×'tir. Bu nedenle accuracy tek başına yanıltıcıdır; macro-F1, balanced accuracy ve sınıf bazlı duyarlılık raporlanmıştır.

Grafik: `class_distribution.png`

### 2.3 Metadata ve görüntü bulguları

- **Hasta/lezyon yapısı:** 1373 benzersiz hasta, görüntü başına ortalama 1.67; 544 hastanın birden fazla görüntüsü var.
- **Yaş:** Ortalama 60.5. En genç grup NEV (medyan ~35), en yaşlı grup SCC (medyan ~69). Grafik: `age_by_class.png`.
- **Vücut bölgesi:** ACK ağırlıklı ön kol ve yüzde, NEV ağırlıklı sırt ve gövdede görülür. Grafik: `localization_by_class.png`.
- **Eksik değer ve etiket sızıntısı riski:** Cinsiyet, sigara, cilt kanseri öyküsü gibi klinik sütunlar yaklaşık %35 eksiktir ve eksiklik sınıfa göre eşit dağılmaz (ACK, NEV, SEK'te çoğunlukla boş; BCC, SCC, MEL'de dolu). Bu sütunlar modele girdi yapılırsa eksiklik sınıfı ele verir. **Model yalnızca görüntüyle eğitilmiştir.** Grafik: `sex_by_class.png`.
- **Görüntü boyutları:** Görüntüler karedir ancak 504 farklı çözünürlük (150–3100 piksel) vardır. Eğitimde 224×224'e en-boy oranı korunarak yeniden boyutlandırılır (letterbox). Grafik: `image_stats.png`.
- **Kalem işaretleri:** Bazı ACK, BCC, SCC görüntülerinde lezyon çevresinde mavi/mor kalem çizimleri vardır (`samples.png`). Model lezyon yerine bu işaretleri öğrenebilir; bu risk Grad-CAM ile kontrol edilmelidir.

---

## 3. Veri bölme

Aynı hastanın görüntüleri tek bir bölümde kalacak şekilde (`patient_id`) bölme yapılmıştır. Görüntü düzeyinde rastgele %85/%15 bölmede test görüntülerinin **%59.7'sinin hastası eğitim kümesinde de bulunur**; bu, test sonucunu şişirir. Hasta bazlı bölme bunu engeller.

| Sınıf | Train | Validation | Test | Toplam |
|---|---:|---:|---:|---:|
| ACK | 506 | 109 | 108 | 723 |
| BCC | 583 | 125 | 125 | 833 |
| NEV | 170 | 36 | 37 | 243 |
| SCC | 129 | 27 | 28 | 184 |
| SEK | 164 | 35 | 35 | 234 |
| **Toplam** | **1552** | **332** | **333** | **2217** |

**Veri temizliği:** 3 bire bir aynı piksel kopyası tekilleştirildi; aynı fotoğrafın farklı sınıf etiketiyle tekrarlandığı 26 çelişkili görüntü çıkarıldı. **Sızıntı kontrolü:** 1346 hasta grubunun hiçbiri birden fazla bölümde yer almıyor.

Grafik: `split_distribution.png`

---

## 4. Yöntem

| Ayar | Değer |
|---|---|
| Mimari | DenseNet121 (`timm`), ImageNet ağırlıklarıyla başlatıldı, tüm katmanlar eğitildi |
| Giriş | 224×224, letterbox, ImageNet normalizasyonu |
| Augmentation (yalnızca train) | Yatay çevirme (%50), hafif Affine (%50; ±8°, ±%3 kaydırma, 0.95–1.05 ölçek), parlaklık/kontrast (%40) |
| Optimizer | AdamW, zirve LR 3e-4 |
| LR planı | 4 epoch warmup (3e-5 → 3e-4), ardından cosine azalma |
| Kayıp | Cross-entropy, sınıf ağırlıklı (`sqrt` dengeleme) |
| Seçim ölçütü | En yüksek validation macro-F1 (eşitlikte düşük val loss) |
| Early stopping | eşik 10 epoch |
| Donanım | Apple Silicon (MPS) |

Model seçimi yalnızca validation kümesiyle yapılmış, test kümesi yalnızca nihai değerlendirmede kullanılmıştır.

---

## 5. Eğitim süreci

Eğitim iki aşamada yürütülmüştür: epoch 1–43 ilk aşama, epoch 44–74 devam eğitimi aşamasıdır. Aşama geçişinde ayarlar değiştiği için train loss'ta ani bir düşüş görülür (epoch 43 → 44); bu bir öğrenme sıçraması değil, ayar değişikliği sonucudur ve grafikte işaretlenmiştir.

| Gözlem | Değer |
|---|---|
| Aşama 1 en iyi validation macro-F1 | 0.668 (epoch 42) |
| Aşama 2 en iyi validation macro-F1 | **0.690 (epoch 59), seçilen `best.pt`** |
| Epoch 44–74 train accuracy | 0.81 → 0.89 |
| Epoch 44–74 validation accuracy | 0.72–0.74 (düz) |

Devam eğitiminde train metrikleri yükselirken validation yerinde kaldı; yani ek eğitim genelleme kazancı sağlamadı, daha çok ezberleme getirdi. En iyi epoch'un `best.pt` ile seçilmesi bu nedenle önemlidir.

Grafik: `curves_densenet121_phases.png`

---

## 6. Test sonuçları (DenseNet121, 333 görüntü)

### 6.1 Genel metrikler

| Metrik | Değer |
|---|---:|
| Accuracy | 0.7568 |
| Balanced accuracy | 0.7125 |
| Macro precision | 0.7004 |
| Macro recall (= balanced accuracy) | 0.7125 |
| **Macro F1** | **0.7020** |
| Ağırlıklı F1 | 0.7574 |
| Macro özgüllük | 0.9347 |
| Macro ROC-AUC (OvR) | 0.8976 |
| Macro average precision (OvR) | 0.7272 |
| Cross-entropy | 0.7519 |

### 6.2 Sınıf bazında

| Sınıf | N | Precision | Duyarlılık | Özgüllük | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACK | 108 | 0.878 | 0.731 | 0.951 | 0.798 | 0.942 | 0.900 |
| BCC | 125 | 0.776 | 0.832 | 0.856 | 0.803 | 0.912 | 0.825 |
| NEV | 37 | 0.688 | 0.892 | 0.949 | 0.776 | 0.955 | 0.753 |
| SCC | 28 | 0.379 | 0.393 | 0.941 | 0.386 | 0.783 | 0.396 |
| SEK | 35 | 0.781 | 0.714 | 0.977 | 0.746 | 0.896 | 0.762 |

### 6.3 Karışıklık matrisi (satır: gerçek, sütun: tahmin)

| Gerçek \ Tahmin | ACK | BCC | NEV | SCC | SEK |
|---|---:|---:|---:|---:|---:|
| **ACK** | **79** | 15 | 4 | 8 | 2 |
| **BCC** | 7 | **104** | 3 | 9 | 2 |
| **NEV** | 0 | 1 | **33** | 1 | 2 |
| **SCC** | 3 | 13 | 0 | **11** | 1 |
| **SEK** | 1 | 1 | 8 | 0 | **25** |

Grafik: `confusion_matrix.png`

### 6.4 Yorum

- **Güçlü sınıflar:** BCC, ACK ve NEV'de F1 0.78–0.80, ROC-AUC 0.91–0.96.
- **Zayıf sınıf SCC:** 28 SCC görüntüsünün yalnızca 11'i doğru bulundu; 13'ü BCC, 3'ü ACK olarak tahmin edildi. SCC'nin ROC-AUC değeri de en düşük (0.783). Nedenler: az örnek (184 görüntü) ve SCC, BCC ile ACK'nin görsel olarak çok benzemesi. Bu karışıklıklar klinik olarak da bilinen zorluklardır.
- **Diğer karışıklıklar:** ACK → BCC (15) ve ACK → SCC (8) ile SEK → NEV (8) en belirgin hatalardır.
- **Kötü huylu / iyi huylu ayrımı:** Kötü huylu grupta (BCC + SCC, 153 görüntü) yalnızca 6 görüntü iyi huylu (NEV/SEK) olarak tahmin edilmiştir (yaklaşık %3.9). Yani model sınıf içi ayrımda zayıf olsa da kötü ile iyi huylu ayrımında çok daha güvenilirdir. Bu, yanlış negatifin en pahalı olduğu klinik bağlamda önemlidir.
- **Güven skoru:** Doğru tahminlerde ortalama güven 0.73, yanlış tahminlerde 0.58 (model belirsizken daha çok yanılıyor). Ancak güven ≥0.9 olan tahminlerin bile %88'i doğrudur; bazı hatalar yüksek güvenle yapılmıştır.

| Güven aralığı | N | Doğruluk |
|---|---:|---:|
| < 0.5 | 57 | 0.51 |
| 0.5–0.7 | 105 | 0.69 |
| 0.7–0.9 | 114 | 0.89 |
| ≥ 0.9 | 57 | 0.88 |

---

## 7. Grad-CAM analizi

Grad-CAM, modelin tahmin ettiği sınıf için görüntünün hangi bölgelerine dayandığını gösterir. Isı haritasının lezyonda yoğunlaşması modelin doğru bölgeye baktığını gösterir ancak tahminin doğru sınıf olduğunu garanti etmez. SCC, BCC ve ACK görsel olarak benzer olduğundan model lezyona bakarak yanlış sınıfı seçebilir. Hedef sınıf değiştirilerek (gerçek sınıf için ısı haritası) iki sınıfın dayandığı bölgeler karşılaştırılabilir.

Örnek inceleme görüntüleri (`predictions.csv`):

| Durum | Görüntü | Gerçek → Tahmin | Güven |
|---|---|---|---:|
| Yüksek güvenli hata | `SEK/PAT_1871_3666_675.png` | SEK → NEV | 0.96 |
| Yüksek güvenli hata | `SCC/PAT_497_943_580.png` | SCC → BCC | 0.93 |
| Doğru SCC | `SCC/PAT_454_884_28.png` | SCC → SCC | 0.96 |

*(Grad-CAM görselleri uygulamadan eklenecek: [ ] doğru tahmin, [ ] hatalı tahmin, [ ] kalem işaretli görüntü kontrolü.)*


![Karışıklık matrisi](confusion_matrix.png)
