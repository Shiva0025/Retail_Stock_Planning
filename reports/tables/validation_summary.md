| display | val WAPE % | n_configs | tuning fit s | params |
|---|---|---|---|---|
| LightGBM | 73.3 | 4.0 | 30.2 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie'} |
| PCA + LightGBM | 74.2 | 4.0 | 43.1 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8, 'num_leaves': 255, 'objective': 'tweedie', 'n_components': None} |
| XGBoost | 74.7 | 4.0 | 18.1 | {'n_estimators': 400, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'max_depth': 8, 'objective': 'reg:tweedie'} |
| CatBoost | 75.6 | 4.0 | 24.9 | {'iterations': 400, 'learning_rate': 0.08, 'depth': 8, 'loss_function': 'Tweedie:variance_power=1.5'} |
| Hist Gradient Boosting | 76.7 | 4.0 | 26.1 | {'max_iter': 400, 'min_samples_leaf': 50, 'max_leaf_nodes': 31, 'loss': 'squared_error'} |
| Random Forest | 77.2 | 4.0 | 209.9 | {'n_estimators': 150, 'max_features': 0.5, 'max_depth': 18, 'min_samples_leaf': 20} |
| Gradient Boosting | 78.2 | 4.0 | 932.4 | {'n_estimators': 200, 'subsample': 0.8, 'min_samples_leaf': 50, 'max_depth': 5, 'learning_rate': 0.1} |
| Moving average (28d to t-14) | 78.4 |  |  | {} |
| Decision Tree | 78.9 | 4.0 | 21.5 | {'max_depth': 12, 'min_samples_leaf': 200} |
| PCA + Ridge | 81.5 | 7.0 | 3.4 | {'alpha': 1000.0, 'n_components': None} |
| Ridge (no PCA) | 81.6 | 3.0 | 6.1 | {'alpha': 1000.0} |
| Seasonal naive y[t-14] | 91.3 |  |  | {} |
| AdaBoost | 123.8 | 4.0 | 521.3 | {'n_estimators': 100, 'learning_rate': 0.5, 'loss': 'linear', 'base_max_depth': 8, 'base_min_samples_leaf': 50} |