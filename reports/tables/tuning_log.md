| model | params | val_wape | fit_s | predict_s |
|---|---|---|---|---|
| decision_tree | {'max_depth': 8, 'min_samples_leaf': 50} | 79.13 | 2.39 | 0.26 |
| decision_tree | {'max_depth': 8, 'min_samples_leaf': 200} | 79.24 | 2.39 | 0.26 |
| decision_tree | {'max_depth': 8, 'min_samples_leaf': 500} | 79.77 | 2.33 | 0.27 |
| decision_tree | {'max_depth': 12, 'min_samples_leaf': 50} | 79.15 | 3.23 | 0.38 |
| decision_tree | {'max_depth': 12, 'min_samples_leaf': 200} | 78.94 | 3.18 | 0.37 |
| decision_tree | {'max_depth': 12, 'min_samples_leaf': 500} | 79.48 | 2.95 | 0.36 |
| decision_tree | {'max_depth': 16, 'min_samples_leaf': 50} | 79.77 | 4.14 | 0.53 |
| decision_tree | {'max_depth': 16, 'min_samples_leaf': 200} | 78.98 | 3.64 | 0.46 |
| decision_tree | {'max_depth': 16, 'min_samples_leaf': 500} | 79.42 | 3.19 | 0.40 |
| decision_tree | {'max_depth': 20, 'min_samples_leaf': 50} | 80.30 | 4.27 | 0.58 |
| decision_tree | {'max_depth': 20, 'min_samples_leaf': 200} | 78.99 | 3.69 | 0.48 |
| decision_tree | {'max_depth': 20, 'min_samples_leaf': 500} | 79.44 | 3.16 | 0.43 |
| random_forest | {'n_estimators': 150, 'max_depth': 18, 'min_samples_leaf': 10, 'max_features': 0.33} | 77.23 | 30.36 | 18.13 |
| random_forest | {'n_estimators': 150, 'max_depth': 18, 'min_samples_leaf': 10, 'max_features': 0.5} | 77.28 | 54.59 | 16.98 |
| random_forest | {'n_estimators': 150, 'max_depth': 18, 'min_samples_leaf': 20, 'max_features': 0.33} | 77.13 | 34.74 | 17.42 |
| random_forest | {'n_estimators': 150, 'max_depth': 18, 'min_samples_leaf': 20, 'max_features': 0.5} | 77.16 | 52.50 | 16.66 |
| random_forest | {'n_estimators': 150, 'max_depth': 24, 'min_samples_leaf': 10, 'max_features': 0.33} | 77.45 | 39.59 | 23.75 |
| random_forest | {'n_estimators': 150, 'max_depth': 24, 'min_samples_leaf': 10, 'max_features': 0.5} | 77.58 | 62.60 | 23.44 |
| random_forest | {'n_estimators': 150, 'max_depth': 24, 'min_samples_leaf': 20, 'max_features': 0.33} | 77.21 | 38.82 | 21.41 |
| random_forest | {'n_estimators': 150, 'max_depth': 24, 'min_samples_leaf': 20, 'max_features': 0.5} | 77.24 | 59.96 | 20.95 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 4, 'loss': 'linear', 'learning_rate': 0.1} | 94.27 | 129.77 | 27.20 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 4, 'loss': 'linear', 'learning_rate': 0.5} | 247.78 | 94.20 | 24.71 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 4, 'loss': 'square', 'learning_rate': 0.1} | 86.88 | 156.24 | 27.83 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 4, 'loss': 'square', 'learning_rate': 0.5} | 172.82 | 100.43 | 24.87 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 4, 'loss': 'exponential', 'learning_rate': 0.1} | 93.07 | 139.24 | 24.36 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 4, 'loss': 'exponential', 'learning_rate': 0.5} | 300.69 | 101.69 | 24.03 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 8, 'loss': 'linear', 'learning_rate': 0.1} | 84.35 | 223.89 | 30.06 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 8, 'loss': 'linear', 'learning_rate': 0.5} | 123.83 | 168.70 | 27.95 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 8, 'loss': 'square', 'learning_rate': 0.1} | 79.32 | 254.39 | 33.28 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 8, 'loss': 'square', 'learning_rate': 0.5} | 84.87 | 181.79 | 28.78 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 8, 'loss': 'exponential', 'learning_rate': 0.1} | 83.84 | 221.09 | 31.04 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 8, 'loss': 'exponential', 'learning_rate': 0.5} | 131.41 | 163.76 | 26.50 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 12, 'loss': 'linear', 'learning_rate': 0.1} | 80.76 | 308.15 | 41.28 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 12, 'loss': 'linear', 'learning_rate': 0.5} | 113.30 | 233.76 | 35.13 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 12, 'loss': 'square', 'learning_rate': 0.1} | 77.52 | 325.68 | 40.99 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 12, 'loss': 'square', 'learning_rate': 0.5} | 79.51 | 274.16 | 41.27 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 12, 'loss': 'exponential', 'learning_rate': 0.1} | 80.73 | 328.40 | 41.61 |
| adaboost | {'n_estimators': 100, 'base_min_samples_leaf': 50, 'base_max_depth': 12, 'loss': 'exponential', 'learning_rate': 0.5} | 109.87 | 253.22 | 35.69 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 5, 'learning_rate': 0.1} | 78.17 | 322.41 | 19.33 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 5, 'learning_rate': 0.2} | 78.02 | 502.23 | 17.51 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 7, 'learning_rate': 0.1} | 77.67 | 689.54 | 20.27 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 7, 'learning_rate': 0.2} | 77.80 | 664.78 | 18.72 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 8, 'objective': 'reg:squarederror'} | 76.99 | 5.85 | 9.12 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 8, 'objective': 'reg:tweedie'} | 74.72 | 7.97 | 9.47 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 10, 'objective': 'reg:squarederror'} | 77.12 | 9.67 | 13.12 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 10, 'objective': 'reg:tweedie'} | 74.73 | 12.04 | 14.26 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 12, 'objective': 'reg:squarederror'} | 77.91 | 19.18 | 20.12 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 12, 'objective': 'reg:tweedie'} | 74.20 | 20.20 | 22.76 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'regression', 'min_child_samples': 20} | 77.03 | 17.69 | 75.97 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'regression', 'min_child_samples': 100} | 77.37 | 14.98 | 84.67 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'min_child_samples': 20} | 73.32 | 10.33 | 38.93 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'min_child_samples': 100} | 73.43 | 10.65 | 55.69 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 511, 'objective': 'regression', 'min_child_samples': 20} | 77.48 | 17.51 | 99.15 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 511, 'objective': 'regression', 'min_child_samples': 100} | 77.66 | 20.60 | 152.95 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 511, 'objective': 'tweedie', 'min_child_samples': 20} | 72.34 | 22.45 | 74.01 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 511, 'objective': 'tweedie', 'min_child_samples': 100} | 72.68 | 25.50 | 95.04 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'regression', 'min_child_samples': 20} | 78.10 | 32.75 | 171.85 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'regression', 'min_child_samples': 100} | 78.13 | 41.25 | 287.52 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20} | 71.82 | 35.83 | 109.47 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 100} | 72.38 | 37.75 | 170.76 |
| ridge | {'alpha': 100.0} | 81.69 | 0.50 | 5.20 |
| ridge | {'alpha': 1000.0} | 81.56 | 0.41 | 5.17 |
| ridge | {'alpha': 10000.0} | 81.70 | 0.38 | 5.15 |
| ridge | {'alpha': 100000.0} | 83.57 | 0.41 | 5.19 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 3} | 91.52 | 0.51 | 5.60 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 5} | 92.66 | 0.49 | 6.10 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 8} | 88.19 | 0.60 | 5.85 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 12} | 88.01 | 0.53 | 5.77 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 16} | 85.13 | 0.51 | 6.01 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 20} | 82.75 | 0.53 | 5.99 |
| pca_ridge | {'alpha': 1000.0, 'n_components': None} | 81.54 | 0.53 | 6.18 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20, 'n_components': 5} | 74.88 | 27.08 | 90.49 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20, 'n_components': 10} | 73.43 | 29.88 | 97.32 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20, 'n_components': 16} | 72.21 | 33.74 | 109.00 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 1023, 'objective': 'tweedie', 'min_child_samples': 20, 'n_components': None} | 71.86 | 42.14 | 113.14 |