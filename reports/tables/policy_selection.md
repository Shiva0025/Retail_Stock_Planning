| display | val_wape | k_selected | val_nsc_baseline_q=yhat | val_nsc_policy |
|---|---|---|---|---|
| LightGBM | 0.7182 | 0.4000 | 1.2204 | 1.1461 |
| PCA + LightGBM | 0.7186 | 0.4000 | 1.2106 | 1.1458 |
| XGBoost | 0.7420 | 0.5000 | 1.2632 | 1.1776 |
| Random Forest | 0.7713 | 0.2000 | 1.1685 | 1.1550 |
| AdaBoost | 0.7752 | 0.2000 | 1.1752 | 1.1621 |
| Gradient Boosting | 0.7767 | 0.2000 | 1.1776 | 1.1618 |
| Moving average (28d to t-14) | 0.7840 | 0.1000 | 1.1808 | 1.1752 |
| Decision Tree | 0.7894 | 0.2000 | 1.1972 | 1.1813 |
| PCA + Ridge | 0.8154 | 0.2000 | 1.2515 | 1.2424 |
| Ridge (no PCA) | 0.8156 | 0.2000 | 1.2518 | 1.2426 |
| Seasonal naive y[t-14] | 0.9132 | 0.2000 | 1.3729 | 1.3703 |