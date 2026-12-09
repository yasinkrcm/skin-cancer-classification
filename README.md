# Cilt kanseri sınıflandırma (timm) — analiz, 3 model karşılaştırma, Grad-CAM GUI, iOS

Veri: https://www.kaggle.com/datasets/mahdavi1202/skin-cancer (HAM10000 tarzı: görüntüler + metadata CSV bekleniyor; düz sınıf klasörleri de desteklenir.)

## 0. Kurulum (Python 3.11–3.13)

**macOS / Linux**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# NVIDIA GPU (Linux/Windows) için önce pytorch.org'daki komutla CUDA'lı torch kurun, ör:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r requirements-app.txt -r requirements-api.txt
```
**Windows (PowerShell)**
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-app.txt -r requirements-api.txt
```
Aşağıdaki komutlar `python` ile yazıldı; venv aktifken (Windows'ta `.\.venv\Scripts\python.exe`) çalıştırın.
`--device auto` sırasıyla CUDA → MPS (Mac GPU) → CPU seçer.

Sistemi önce sahte veriyle sınayabilirsiniz: `python tests/make_synthetic.py skin-cancer-demo` ve aşağıda `skin-cancer` yerine `skin-cancer-demo` kullanın.

## 1. Veri indirme
Kaggle'dan indirip zip'i proje klasöründe `skin-cancer/` içine çıkarın (veya `kaggle datasets download -d mahdavi1202/skin-cancer --unzip -p skin-cancer`).

## 2. Veriyi incele + anlam/bağlam
```bash
python analyze_data.py --source skin-cancer
```
`output/analysis/analysis_report.md` + grafikler: sınıf dağılımı ve dengesizlik, yaş/cinsiyet/bölge, görüntü boyutları, örnek görüntüler, **lezyon sızıntısı riski**, klinik sınıf açıklamaları (`class_info.py`).
Sütunlar otomatik bulunur; bulunamazsa `--metadata dosya.csv --image-col image_id --label-col dx --group-col lesion_id`.

## 3. Bölme (grup bütünlüğü korunur)
```bash
python split.py --source skin-cancer --output Dataset --seed 42
python analyze_data.py --dataset Dataset
```
%70/15/15. Aynı `lesion_id` (hasta grubu) yalnızca tek bölümde olur; bire bir aynı pikseller tekilleştirilir. Rapor: bölme tablosu + sızıntı kontrolü.

## 4. Deneme (1–2 epoch)
```bash
python train.py --data Dataset --model resnet18 --epochs 2 --batch-size 16 --image-size 224 --optimizer adamw --class-weights sqrt --device auto
```

## 5. Üç modelin ana eğitimi
Varsayılan üçlü: `resnet18` (küçük), `resnet50` (orta), `convnext_tiny` (modern). Değiştirmek için `--models` (liste: `python train.py --list-models`; ör. `efficientnet_b0 efficientnet_b2 efficientnet_b3`).
```bash
python train_all.py --data Dataset --epochs 50 --patience 10 --batch-size 32 --image-size 224 \
  --optimizer adamw --transfer-learning --augmentation --class-weights sqrt --seed 42 --device auto
```
- Her koşu `output/train/<model>_<zaman>/` altında `best.pt`, `history.csv`, `curves.png` (train/val loss, accuracy, macro-F1) üretir.
- `best.pt` = en yüksek validation macro-F1 epoch'u. `--patience` early stopping'dir.
- GPU belleği yetmezse `--batch-size 8`. Mac MPS'te `--amp` zaten kapalıdır (yalnız CUDA).
- Sınıf dengesizliği için `--class-weights sqrt` (yumuşak) veya `balanced`.

## 6. Karşılaştırma
```bash
python compare_models.py --data Dataset --device auto
```
`output/comparison/` : `comparison_report.md`, `comparison.csv`, `curves_all.png`, `curves_<model>.png`, `test_metrics.png`, `confusion_matrices.png`, `roc_curves.png`, `efficiency.png`.
**Model seçimi validation macro-F1'e göre**, rapor edilen sayılar test kümesindendir (test ile seçim yapmayın). Mel/bcc/akiec duyarlılığı ayrıca tabloya girer. Seçilen ağırlığın yolu ekrana yazılır.

Tek model detayı: `python validate.py --checkpoint <best.pt> --split test`, örnek tahmin/Grad-CAM görselleri:
```bash
python prediction.py --checkpoint <best.pt> --split test --per-class 5
python grad_cam.py   --checkpoint <best.pt> --split test --per-class 5
```

## 7. Grad-CAM masaüstü uygulaması
Seçilen `best.pt` dosyasını `weights/best.pt` olarak kopyalayın, sonra:
```bash
python app.py            # veya ./start_app.sh (macOS/Linux), Cilt_Analiz.cmd (Windows)
python app.py --checkpoint output/train/<koşu>/best.pt --device cpu
```
Görüntü yükle → Tahmin yap → Grad-CAM oluştur (hedef sınıf seçilebilir) → PNG kaydet.

## 8. Web backend + iOS
```bash
CHECKPOINT=weights/best.pt python -m uvicorn api:app --host 0.0.0.0 --port 8000
# Windows PowerShell: $env:CHECKPOINT='weights\best.pt'; python -m uvicorn api:app --host 0.0.0.0 --port 8000
```
Uç noktalar: `GET /health`, `GET /classes`, `POST /predict` (multipart `file`), `POST /gradcam?target=mel` (JSON içinde base64 ısı haritası/bindirme). Swagger: `http://localhost:8000/docs`. İsteğe bağlı `API_KEY` ortam değişkeni → istemci `X-API-Key` gönderir.
iOS: `ios/README_iOS.md`.

## Sunum için kontrol listesi
Sınıf dağılım tablosu · bölme tablosu + sızıntı kontrolü · train/val eğrileri · test Accuracy/Precision/Recall/F1 · confusion matrix · ROC · Grad-CAM örnekleri (doğru ve yanlış tahmin) · model karşılaştırma + seçim gerekçesi · GUI/iOS demosu.

> Eğitim amaçlı proje; çıktılar tıbbi tanı değildir.
