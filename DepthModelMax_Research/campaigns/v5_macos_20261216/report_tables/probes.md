|  | rmse_logscale | mean_absrel_after | corr_pred_y |
|---|---|---|---|
| zero_correction(raw) | 0.1757 | 0.1266 |  |
| global_mean_cv | 0.1566 | 0.1232 | -0.2719 |
| domain_label_mean_cv(oracle-domain) | 0.1518 | 0.1140 | 0.1604 |
| scalar_features_ridge_cv | 0.1655 | 0.1297 | 0.0354 |
| pooled_cls+neck0_ridge_cv | 0.1514 | 0.1165 | 0.1396 |
| pooled_cls+neck0_pca32_ridge_cv | 0.1535 | 0.1203 | 0.0436 |
| scalar+pooled_pca32_ridge_cv | 0.1535 | 0.1203 | 0.0437 |
| oracle_median_alignment(per-image, upper bound) | 0.0000 | 0.0472 | 1.0000 |
| pooled_pca32_ridge_leave_one_DOMAIN_out | 0.1593 | 0.1269 | -0.2704 |
