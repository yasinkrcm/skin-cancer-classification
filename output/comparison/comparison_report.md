# Model karşılaştırma raporu

Model seçimi validation macro-F1'e göre yapılmıştır. **Seçilen model: `densenet169`**. Metrikler test kümesindendir.

| model       |   params_M |   best_epoch |   epochs_run |   train_min |   val_macro_f1 |   test_accuracy |   test_balanced_acc |   test_macro_precision |   test_macro_recall |   test_macro_f1 |   test_macro_auc |   latency_ms |   recall_BCC |   recall_SCC |   recall_ACK |
|:------------|-----------:|-------------:|-------------:|------------:|---------------:|----------------:|--------------------:|-----------------------:|--------------------:|----------------:|-----------------:|-------------:|-------------:|-------------:|-------------:|
| densenet169 |    12.4928 |           36 |           51 |    136.932  |         0.7102 |          0.7477 |              0.6889 |                 0.6972 |              0.6889 |          0.6865 |           0.9037 |      17.7699 |        0.824 |       0.3214 |       0.75   |
| densenet121 |     6.959  |           39 |           54 |     77.3933 |         0.6931 |          0.7508 |              0.6818 |                 0.7009 |              0.6818 |          0.6862 |           0.9085 |       9.298  |        0.816 |       0.2857 |       0.787  |
| densenet201 |    18.1025 |           10 |           25 |     41.5583 |         0.6815 |          0.6967 |              0.6565 |                 0.6467 |              0.6565 |          0.6432 |           0.9115 |      15.9106 |        0.776 |       0.3571 |       0.6574 |

## Grafikler

![curves](curves_all.png)

![test](test_metrics.png)

![cm](confusion_matrices.png)

![roc](roc_curves.png)

![eff](efficiency.png)
