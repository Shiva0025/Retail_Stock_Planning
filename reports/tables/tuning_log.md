| model | params | val_wape | fit_s | predict_s |
|---|---|---|---|---|
| decision_tree | {'max_depth': 8, 'min_samples_leaf': 50} | 79.13 | 4.74 | 0.46 |
| decision_tree | {'max_depth': 8, 'min_samples_leaf': 200} | 79.24 | 4.82 | 0.45 |
| decision_tree | {'max_depth': 12, 'min_samples_leaf': 50} | 79.15 | 6.03 | 0.69 |
| decision_tree | {'max_depth': 12, 'min_samples_leaf': 200} | 78.94 | 5.88 | 0.66 |
| random_forest | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 12, 'min_samples_leaf': 20} | 77.21 | 49.72 | 11.59 |
| random_forest | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 12, 'min_samples_leaf': 100} | 77.59 | 48.56 | 11.31 |
| random_forest | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 18, 'min_samples_leaf': 20} | 77.16 | 59.14 | 17.56 |
| random_forest | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 18, 'min_samples_leaf': 100} | 77.45 | 52.49 | 15.05 |
| adaboost | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 4, 'base_min_samples_leaf': 50} | 247.78 | 87.41 | 23.41 |
| adaboost | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 4, 'base_min_samples_leaf': 200} | 129.89 | 63.94 | 13.80 |
| adaboost | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 8, 'base_min_samples_leaf': 50} | 123.83 | 189.42 | 28.79 |
| adaboost | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 8, 'base_min_samples_leaf': 200} | 126.27 | 180.56 | 28.50 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 3, 'learning_rate': 0.05} | 79.17 | 176.46 | 10.06 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 3, 'learning_rate': 0.1} | 78.88 | 190.16 | 11.39 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 5, 'learning_rate': 0.05} | 78.28 | 287.90 | 12.48 |
| gradient_boosting | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 5, 'learning_rate': 0.1} | 78.17 | 277.88 | 11.38 |
| hist_gradient_boosting | {'max_iter': 400, 'min_samples_leaf': 50, 'max_leaf_nodes': 31, 'loss': 'squared_error'} | 76.72 | 3.75 | 29.05 |
| hist_gradient_boosting | {'max_iter': 400, 'min_samples_leaf': 50, 'max_leaf_nodes': 31, 'loss': 'poisson'} | 76.84 | 5.53 | 21.81 |
| hist_gradient_boosting | {'max_iter': 400, 'min_samples_leaf': 50, 'max_leaf_nodes': 127, 'loss': 'squared_error'} | 77.41 | 7.86 | 45.37 |
| hist_gradient_boosting | {'max_iter': 400, 'min_samples_leaf': 50, 'max_leaf_nodes': 127, 'loss': 'poisson'} | 77.05 | 8.91 | 25.36 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 6, 'objective': 'reg:squarederror'} | 77.38 | 3.04 | 5.65 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 6, 'objective': 'reg:tweedie'} | 75.25 | 4.22 | 5.65 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 8, 'objective': 'reg:squarederror'} | 76.99 | 5.21 | 7.05 |
| xgboost | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 8, 'objective': 'reg:tweedie'} | 74.72 | 5.65 | 7.25 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 63, 'objective': 'regression'} | 77.00 | 4.35 | 18.41 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 63, 'objective': 'tweedie'} | 74.76 | 4.72 | 18.83 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'regression'} | 77.03 | 10.39 | 56.81 |
| lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie'} | 73.32 | 10.70 | 39.43 |
| catboost | {'iterations': 400, 'learning_rate': 0.08, 'depth': 6, 'loss_function': 'RMSE'} | 76.62 | 4.56 | 0.80 |
| catboost | {'iterations': 400, 'learning_rate': 0.08, 'depth': 6, 'loss_function': 'Tweedie:variance_power=1.5'} | 75.99 | 6.05 | 0.86 |
| catboost | {'iterations': 400, 'learning_rate': 0.08, 'depth': 8, 'loss_function': 'RMSE'} | 76.50 | 6.27 | 0.88 |
| catboost | {'iterations': 400, 'learning_rate': 0.08, 'depth': 8, 'loss_function': 'Tweedie:variance_power=1.5'} | 75.58 | 7.98 | 0.92 |
| ridge | {'alpha': 0.1} | 81.66 | 5.38 | 4.79 |
| ridge | {'alpha': 10.0} | 81.70 | 0.37 | 4.79 |
| ridge | {'alpha': 1000.0} | 81.56 | 0.36 | 4.78 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 3} | 91.52 | 0.49 | 5.66 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 5} | 92.66 | 0.47 | 5.67 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 8} | 88.19 | 0.49 | 5.78 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 12} | 88.01 | 0.50 | 5.76 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 16} | 85.13 | 0.47 | 5.85 |
| pca_ridge | {'alpha': 1000.0, 'n_components': 20} | 82.75 | 0.49 | 5.87 |
| pca_ridge | {'alpha': 1000.0, 'n_components': None} | 81.54 | 0.52 | 5.98 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': 5} | 77.28 | 8.75 | 38.76 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': 10} | 75.92 | 9.62 | 43.68 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': 16} | 74.63 | 11.40 | 46.90 |
| pca_lightgbm | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': None} | 74.18 | 13.34 | 48.84 |