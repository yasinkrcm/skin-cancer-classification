# densenet169 · test

Checkpoint: `/Users/yasinkaracam/Documents/Projects/Derin Öğrenme /output/train/densenet169_20261210T193602_169486Z/best.pt`

Seçilen epoch: 36

| Metrik | Değer |
|---|---:|
| Görüntü sayısı | 333 |
| Cross-entropy | 0.7604 |
| Accuracy | 0.7477 |
| Balanced accuracy | 0.6889 |
| Macro precision | 0.6972 |
| Macro F1 | 0.6865 |
| Ağırlıklı F1 | 0.7462 |
| Macro özgüllük | 0.9304 |
| Macro ROC-AUC (OvR) | 0.9037 |
| Macro average precision (OvR) | 0.7329 |

## Sınıf bazında

| Sınıf | N | Precision | Duyarlılık | Özgüllük | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACK | 108 | 0.9101 | 0.7500 | 0.9644 | 0.8223 | 0.9487 | 0.9177 |
| BCC | 125 | 0.7203 | 0.8240 | 0.8077 | 0.7687 | 0.8914 | 0.8125 |
| NEV | 37 | 0.6875 | 0.8919 | 0.9493 | 0.7765 | 0.9702 | 0.8358 |
| SCC | 28 | 0.3750 | 0.3214 | 0.9508 | 0.3462 | 0.8418 | 0.3684 |
| SEK | 35 | 0.7931 | 0.6571 | 0.9799 | 0.7188 | 0.8664 | 0.7301 |

![Karışıklık matrisi](confusion_matrix.png)
