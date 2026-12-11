# densenet121 · test

Checkpoint: `/Users/yasinkaracam/Documents/Projects/Derin Öğrenme /output/train/densenet121_20261211T204558_848908Z/best.pt`

Seçilen epoch: 39

| Metrik | Değer |
|---|---:|
| Görüntü sayısı | 333 |
| Cross-entropy | 0.7131 |
| Accuracy | 0.7508 |
| Balanced accuracy | 0.6818 |
| Macro precision | 0.7009 |
| Macro F1 | 0.6862 |
| Ağırlıklı F1 | 0.7469 |
| Macro özgüllük | 0.9307 |
| Macro ROC-AUC (OvR) | 0.9085 |
| Macro average precision (OvR) | 0.7224 |

## Sınıf bazında

| Sınıf | N | Precision | Duyarlılık | Özgüllük | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACK | 108 | 0.8252 | 0.7870 | 0.9200 | 0.8057 | 0.9487 | 0.9118 |
| BCC | 125 | 0.7500 | 0.8160 | 0.8365 | 0.7816 | 0.9041 | 0.8228 |
| NEV | 37 | 0.7500 | 0.8919 | 0.9628 | 0.8148 | 0.9612 | 0.8044 |
| SCC | 28 | 0.3333 | 0.2857 | 0.9475 | 0.3077 | 0.7824 | 0.3199 |
| SEK | 35 | 0.8462 | 0.6286 | 0.9866 | 0.7213 | 0.9460 | 0.7533 |

![Karışıklık matrisi](confusion_matrix.png)
