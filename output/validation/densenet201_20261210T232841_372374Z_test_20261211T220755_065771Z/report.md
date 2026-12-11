# densenet201 · test

Checkpoint: `/Users/yasinkaracam/Documents/Projects/Derin Öğrenme /output/train/densenet201_20261210T232841_372374Z/best.pt`

Seçilen epoch: 10

| Metrik | Değer |
|---|---:|
| Görüntü sayısı | 333 |
| Cross-entropy | 0.7902 |
| Accuracy | 0.6967 |
| Balanced accuracy | 0.6565 |
| Macro precision | 0.6467 |
| Macro F1 | 0.6432 |
| Ağırlıklı F1 | 0.7017 |
| Macro özgüllük | 0.9191 |
| Macro ROC-AUC (OvR) | 0.9115 |
| Macro average precision (OvR) | 0.7083 |

## Sınıf bazında

| Sınıf | N | Precision | Duyarlılık | Özgüllük | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACK | 108 | 0.8765 | 0.6574 | 0.9556 | 0.7513 | 0.9310 | 0.8841 |
| BCC | 125 | 0.7132 | 0.7760 | 0.8125 | 0.7433 | 0.8905 | 0.8125 |
| NEV | 37 | 0.6735 | 0.8919 | 0.9459 | 0.7674 | 0.9722 | 0.8458 |
| SCC | 28 | 0.2703 | 0.3571 | 0.9115 | 0.3077 | 0.8349 | 0.2742 |
| SEK | 35 | 0.7000 | 0.6000 | 0.9698 | 0.6462 | 0.9287 | 0.7251 |

![Karışıklık matrisi](confusion_matrix.png)
