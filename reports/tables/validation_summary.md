| display | val WAPE % | n_configs | tuning fit s | params |
|---|---|---|---|---|
| LightGBM | 71.8 | 12.0 | 287.3 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20} |
| PCA + LightGBM | 71.9 | 4.0 | 132.8 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20, 'n_components': None} |
| XGBoost | 74.2 | 6.0 | 74.9 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 12, 'objective': 'reg:tweedie'} |
| Random Forest | 77.1 | 8.0 | 373.2 | {'n_estimators': 150, 'max_depth': 18, 'min_samples_leaf': 20, 'max_features': 0.33} |
| AdaBoost | 77.5 | 18.0 | 3658.6 | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 12, 'loss': 'square', 'learning_rate': 0.1} |
| Gradient Boosting | 77.7 | 4.0 | 2179.0 | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 7, 'learning_rate': 0.1} |
| Moving average (28d to t-14) | 78.4 |  |  | {} |
| Decision Tree | 78.9 | 12.0 | 38.6 | {'max_depth': 12, 'min_samples_leaf': 200} |
| PCA + Ridge | 81.5 | 7.0 | 3.7 | {'alpha': 1000.0, 'n_components': None} |
| Ridge (no PCA) | 81.6 | 4.0 | 1.7 | {'alpha': 1000.0} |
| Seasonal naive y[t-14] | 91.3 |  |  | {} |