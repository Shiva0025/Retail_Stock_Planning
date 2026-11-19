| display | val WAPE % | n_configs | tuning fit s | params |
|---|---|---|---|---|
| LightGBM | 73.3 | 4.0 | 30.1 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie'} |
| PCA + LightGBM | 74.2 | 4.0 | 76.1 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': None} |
| XGBoost | 74.7 | 4.0 | 16.6 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 8, 'objective': 'reg:tweedie'} |
| Random Forest | 77.2 | 4.0 | 172.1 | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 18, 'min_samples_leaf': 20} |
| Gradient Boosting | 78.2 | 4.0 | 918.9 | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 5, 'learning_rate': 0.1} |
| Moving average (28d to t-14) | 78.4 |  |  | {} |
| Decision Tree | 78.9 | 4.0 | 10.4 | {'max_depth': 12, 'min_samples_leaf': 200} |
| PCA + Ridge | 81.5 | 7.0 | 3.3 | {'alpha': 1000.0, 'n_components': None} |
| Ridge (no PCA) | 81.6 | 3.0 | 6.2 | {'alpha': 1000.0} |
| Seasonal naive y[t-14] | 91.3 |  |  | {} |
| AdaBoost | 123.8 | 4.0 | 513.2 | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 8, 'base_min_samples_leaf': 50} |