| display | val_wape | k_selected | val_nsc_prov_baseline_q=yhat | val_nsc_prov_policy |
|---|---|---|---|---|
| LightGBM | 0.7332 | 0.3000 | 1.1811 | 1.1416 |
| PCA + LightGBM | 0.7418 | 0.3000 | 1.1677 | 1.1425 |
| XGBoost | 0.7472 | 0.3000 | 1.1945 | 1.1558 |
| CatBoost | 0.7558 | 0.2000 | 1.1753 | 1.1509 |
| Hist Gradient Boosting | 0.7672 | 0.2000 | 1.1869 | 1.1632 |
| Random Forest | 0.7716 | 0.2000 | 1.1683 | 1.1546 |
| Gradient Boosting | 0.7817 | 0.2000 | 1.1843 | 1.1676 |
| Moving average (28d to t-14) | 0.7840 | 0.1000 | 1.1808 | 1.1752 |
| Decision Tree | 0.7894 | 0.2000 | 1.1972 | 1.1813 |
| PCA + Ridge | 0.8154 | 0.2000 | 1.2515 | 1.2424 |
| Ridge (no PCA) | 0.8156 | 0.2000 | 1.2518 | 1.2426 |
| Seasonal naive y[t-14] | 0.9132 | 0.2000 | 1.3729 | 1.3703 |
| AdaBoost | 1.2383 | 0.0000 | 1.4382 | 1.4382 |