# İlerleme listesi

- [ ] 1. Veriyi indir, `skin-cancer/` olarak proje klasörüne koy
- [ ] 2. `analyze_data.py --source skin-cancer` → output/analysis/analysis_report.md
- [ ] 3. `split.py` → Dataset/ ; `analyze_data.py --dataset Dataset` (sızıntı kontrolü)
- [ ] 4. 1–2 epoch deneme eğitimi
- [ ] 5. `train_all.py` (3 model, uzun eğitim, early stopping)
- [ ] 6. `compare_models.py` → output/comparison/
- [ ] 7. Seçilen best.pt → weights/best.pt ; `app.py` ile Grad-CAM GUI
- [ ] 8. `api.py` backend + iOS uygulaması
- [ ] 9. Sunum (sınıf dağılım tablosu, eğri grafikleri, confusion matrix, Grad-CAM örnekleri)


DenseNet tamamlandı