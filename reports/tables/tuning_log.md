| model | params | val_wape | fit_s | predict_s |
|---|---|---|---|---|
| decision_tree | {'max_depth': 8, 'min_samples_leaf': 50} | 79.13 | 2.23 | 0.24 |
| decision_tree | {'max_depth': 8, 'min_samples_leaf': 200} | 79.24 | 2.22 | 0.24 |
| decision_tree | {'max_depth': 12, 'min_samples_leaf': 50} | 79.15 | 3.04 | 0.35 |
| decision_tree | {'max_depth': 12, 'min_samples_leaf': 200} | 78.94 | 2.94 | 0.35 |
| random_forest | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 12, 'min_samples_leaf': 20} | 77.21 | 34.01 | 9.25 |
| random_forest | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 12, 'min_samples_leaf': 100} | 77.59 | 39.03 | 10.33 |
| random_forest | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 18, 'min_samples_leaf': 20} | 77.16 | 52.08 | 16.56 |
| random_forest | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 18, 'min_samples_leaf': 100} | 77.45 | 46.99 | 14.46 |
| adaboost | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 4, 'base_min_samples_leaf': 50} | 247.78 | 93.43 | 23.21 |
| adaboost | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 4, 'base_min_samples_leaf': 200} | 129.89 | 59.05 | 12.34 |
| adaboost | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 8, 'base_min_samples_leaf': 50} | 123.83 | 179.65 | 29.31 |
| adaboost | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 8, 'base_min_samples_leaf': 200} | 126.27 | 181.12 | 30.01 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 3, 'learning_rate': 0.05} | 79.17 | 175.20 | 9.94 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 3, 'learning_rate': 0.1} | 78.88 | 173.60 | 9.64 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 5, 'learning_rate': 0.05} | 78.28 | 284.68 | 12.59 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 5, 'learning_rate': 0.1} | 78.17 | 285.38 | 10.96 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 6, 'objective': 'reg:squarederror'} | 77.38 | 2.59 | 5.28 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 6, 'objective': 'reg:tweedie'} | 75.25 | 3.87 | 5.72 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 8, 'objective': 'reg:squarederror'} | 76.99 | 4.32 | 6.92 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 8, 'objective': 'reg:tweedie'} | 74.72 | 5.80 | 7.24 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 63, 'objective': 'regression'} | 77.00 | 4.45 | 17.88 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 63, 'objective': 'tweedie'} | 74.76 | 4.76 | 19.40 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'regression'} | 77.03 | 10.47 | 58.55 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie'} | 73.32 | 10.39 | 39.91 |
| ridge | {'alpha': 0.1} | 81.66 | 5.52 | 4.78 |
| ridge | {'alpha': 10.0} | 81.70 | 0.37 | 4.82 |
| ridge | {'alpha': 1000.0} | 81.56 | 0.36 | 4.79 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 3} | 91.52 | 0.46 | 5.55 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 5} | 92.66 | 0.50 | 5.60 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 8} | 88.19 | 0.46 | 5.76 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 12} | 88.01 | 0.46 | 5.68 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 16} | 85.13 | 0.48 | 5.80 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 20} | 82.75 | 0.46 | 5.87 |
| pca_ridge | {'alpha': 1000.0, 'n_components': None} | 81.54 | 0.51 | 6.04 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': 5} | 77.28 | 8.47 | 39.57 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': 10} | 75.92 | 17.00 | 59.06 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': 16} | 74.63 | 19.50 | 63.62 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': None} | 74.18 | 31.15 | 66.57 |