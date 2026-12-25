| foundation | eval_set | estimator | n | rmse_logf | bias_logf | absrel_raw_composite | absrel_after_oracle_scale_composite |
|---|---|---|---|---|---|---|---|
| A.vitb | dev_all_orig | F_true | 581 | 0.0000 | 0.0000 | 0.1112 | 0.0531 |
| A.vitb | dev_heldout_cameras(av2 rear) | F_true | 96 | 0.0000 | 0.0000 | 0.1188 | 0.1001 |
| A.vitb | dev_synthetic_zoom_crops | F_true | 581 | 0.0000 | 0.0000 | 0.1362 | 0.0572 |
| A.vitb | dev_all_orig | A_geometric(solver) | 581 | 0.1075 | -0.0626 | 0.1323 | 0.0549 |
| A.vitb | dev_heldout_cameras(av2 rear) | A_geometric(solver) | 96 | 0.0602 | -0.0329 | 0.1207 | 0.0998 |
| A.vitb | dev_synthetic_zoom_crops | A_geometric(solver) | 581 | 0.2004 | -0.1388 | 0.1747 | 0.0570 |
| A.vitb | dev_all_orig | prior_constant | 581 | 0.2911 | 0.2790 | 0.2114 | 0.0705 |
| A.vitb | dev_heldout_cameras(av2 rear) | prior_constant | 96 | 0.2931 | 0.2930 | 0.1851 | 0.1180 |
| A.vitb | dev_synthetic_zoom_crops | prior_constant | 581 | 0.1525 | -0.1261 | 0.1631 | 0.0673 |
| A.vitb | dev_all_orig | B_pooled_ridge | 581 | 0.0711 | 0.0019 | 0.1263 | 0.0544 |
| A.vitb | dev_heldout_cameras(av2 rear) | B_pooled_ridge | 96 | 0.0643 | -0.0173 | 0.1206 | 0.1002 |
| A.vitb | dev_synthetic_zoom_crops | B_pooled_ridge | 581 | 0.0756 | -0.0082 | 0.1519 | 0.0571 |
| A.vitb | dev_all_orig | B_pooled_ridge_residual_on_A | 581 | 0.0712 | 0.0032 | 0.1263 | 0.0544 |
| A.vitb | dev_heldout_cameras(av2 rear) | B_pooled_ridge_residual_on_A | 96 | 0.0631 | -0.0096 | 0.1211 | 0.1003 |
| A.vitb | dev_synthetic_zoom_crops | B_pooled_ridge_residual_on_A | 581 | 0.0789 | -0.0083 | 0.1552 | 0.0572 |
| A.vitb | dev_all_orig | C_spatial_grid_ridge | 581 | 0.0785 | 0.0064 | 0.1231 | 0.0553 |
| A.vitb | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge | 96 | 0.0809 | -0.0226 | 0.1201 | 0.1007 |
| A.vitb | dev_synthetic_zoom_crops | C_spatial_grid_ridge | 581 | 0.0861 | -0.0044 | 0.1527 | 0.0581 |
| A.vitb | dev_all_orig | C_spatial_grid_ridge_residual_on_A | 581 | 0.0783 | 0.0078 | 0.1230 | 0.0555 |
| A.vitb | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge_residual_on_A | 96 | 0.0787 | -0.0164 | 0.1204 | 0.1008 |
| A.vitb | dev_synthetic_zoom_crops | C_spatial_grid_ridge_residual_on_A | 581 | 0.0925 | -0.0041 | 0.1535 | 0.0585 |
| A.vitb | dev_all_orig | D_depthpro2_focal | 581 | 0.0685 | 0.0202 | 0.1243 | 0.0562 |
| A.vitb | dev_heldout_cameras(av2 rear) | D_depthpro2_focal | 96 | 0.0558 | 0.0310 | 0.1223 | 0.1008 |
| A.vitb | dev_synthetic_zoom_crops | D_depthpro2_focal | 581 | 0.2185 | -0.1285 | 0.1757 | 0.0662 |
| A.vitb | dev_all_orig | E_A+D_linear | 581 | 0.1003 | 0.0766 | 0.1333 | 0.0561 |
| A.vitb | dev_heldout_cameras(av2 rear) | E_A+D_linear | 96 | 0.1062 | 0.0991 | 0.1315 | 0.1023 |
| A.vitb | dev_synthetic_zoom_crops | E_A+D_linear | 581 | 0.1184 | -0.0277 | 0.1534 | 0.0558 |
| A.vitb | dev_all_orig | E_A+D+pooled | 581 | 0.0698 | 0.0032 | 0.1262 | 0.0544 |
| A.vitb | dev_heldout_cameras(av2 rear) | E_A+D+pooled | 96 | 0.0622 | -0.0113 | 0.1209 | 0.1002 |
| A.vitb | dev_synthetic_zoom_crops | E_A+D+pooled | 581 | 0.0784 | -0.0086 | 0.1549 | 0.0573 |
| A.vitb | dev_all_orig | E_A+pooled | 581 | 0.0712 | 0.0031 | 0.1263 | 0.0544 |
| A.vitb | dev_heldout_cameras(av2 rear) | E_A+pooled | 96 | 0.0631 | -0.0098 | 0.1211 | 0.1002 |
| A.vitb | dev_synthetic_zoom_crops | E_A+pooled | 581 | 0.0787 | -0.0083 | 0.1551 | 0.0572 |
| A.vitl | dev_all_orig | F_true | 581 | 0.0000 | 0.0000 | 0.0951 | 0.0457 |
| A.vitl | dev_heldout_cameras(av2 rear) | F_true | 96 | 0.0000 | 0.0000 | 0.1132 | 0.0915 |
| A.vitl | dev_all_orig | A_geometric(solver) | 581 | 0.0982 | -0.0696 | 0.1023 | 0.0471 |
| A.vitl | dev_heldout_cameras(av2 rear) | A_geometric(solver) | 96 | 0.1037 | -0.0960 | 0.1287 | 0.0905 |
| A.vitl | dev_all_orig | prior_constant | 581 | 0.0834 | 0.0098 | 0.1220 | 0.0564 |
| A.vitl | dev_heldout_cameras(av2 rear) | prior_constant | 96 | 0.0238 | 0.0238 | 0.1100 | 0.0925 |
| A.vitl | dev_all_orig | B_pooled_ridge | 581 | 0.0322 | -0.0034 | 0.0905 | 0.0463 |
| A.vitl | dev_heldout_cameras(av2 rear) | B_pooled_ridge | 96 | 0.0138 | -0.0041 | 0.1141 | 0.0914 |
| A.vitl | dev_all_orig | B_pooled_ridge_residual_on_A | 581 | 0.0314 | -0.0036 | 0.0945 | 0.0462 |
| A.vitl | dev_heldout_cameras(av2 rear) | B_pooled_ridge_residual_on_A | 96 | 0.0123 | -0.0021 | 0.1135 | 0.0915 |
| A.vitl | dev_all_orig | C_spatial_grid_ridge | 581 | 0.0273 | -0.0019 | 0.0906 | 0.0461 |
| A.vitl | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge | 96 | 0.0170 | -0.0052 | 0.1142 | 0.0914 |
| A.vitl | dev_all_orig | C_spatial_grid_ridge_residual_on_A | 581 | 0.0282 | -0.0018 | 0.0913 | 0.0460 |
| A.vitl | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge_residual_on_A | 96 | 0.0147 | -0.0049 | 0.1141 | 0.0914 |
| A.vitl | dev_all_orig | D_depthpro2_focal | 581 | 0.0685 | 0.0202 | 0.1106 | 0.0495 |
| A.vitl | dev_heldout_cameras(av2 rear) | D_depthpro2_focal | 96 | 0.0558 | 0.0310 | 0.1108 | 0.0929 |
| A.vitl | dev_all_orig | E_A+D_linear | 581 | 0.0482 | 0.0015 | 0.0949 | 0.0472 |
| A.vitl | dev_heldout_cameras(av2 rear) | E_A+D_linear | 96 | 0.0231 | -0.0019 | 0.1143 | 0.0912 |
| A.vitl | dev_all_orig | E_A+D+pooled | 581 | 0.0312 | -0.0035 | 0.0943 | 0.0462 |
| A.vitl | dev_heldout_cameras(av2 rear) | E_A+D+pooled | 96 | 0.0121 | -0.0015 | 0.1134 | 0.0915 |
| A.vitl | dev_all_orig | E_A+pooled | 581 | 0.0314 | -0.0036 | 0.0945 | 0.0462 |
| A.vitl | dev_heldout_cameras(av2 rear) | E_A+pooled | 96 | 0.0123 | -0.0021 | 0.1135 | 0.0915 |
| foundationgeo | dev_all_orig | F_true | 581 | 0.0000 | 0.0000 | 0.0902 | 0.0448 |
| foundationgeo | dev_heldout_cameras(av2 rear) | F_true | 96 | 0.0000 | 0.0000 | 0.0970 | 0.0860 |
| foundationgeo | dev_all_orig | A_geometric(solver) | 581 | 0.0623 | 0.0192 | 0.1005 | 0.0453 |
| foundationgeo | dev_heldout_cameras(av2 rear) | A_geometric(solver) | 96 | 0.0508 | 0.0427 | 0.0986 | 0.0848 |
| foundationgeo | dev_all_orig | prior_constant | 581 | 0.0834 | 0.0098 | 0.1212 | 0.0557 |
| foundationgeo | dev_heldout_cameras(av2 rear) | prior_constant | 96 | 0.0238 | 0.0238 | 0.0963 | 0.0853 |
| foundationgeo | dev_all_orig | B_pooled_ridge | 581 | 0.0343 | 0.0022 | 0.0892 | 0.0461 |
| foundationgeo | dev_heldout_cameras(av2 rear) | B_pooled_ridge | 96 | 0.0256 | 0.0215 | 0.0970 | 0.0855 |
| foundationgeo | dev_all_orig | B_pooled_ridge_residual_on_A | 581 | 0.0322 | 0.0002 | 0.0910 | 0.0452 |
| foundationgeo | dev_heldout_cameras(av2 rear) | B_pooled_ridge_residual_on_A | 96 | 0.0185 | 0.0091 | 0.0972 | 0.0857 |
| foundationgeo | dev_all_orig | C_spatial_grid_ridge | 581 | 0.0407 | 0.0086 | 0.0901 | 0.0461 |
| foundationgeo | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge | 96 | 0.0467 | 0.0421 | 0.0975 | 0.0851 |
| foundationgeo | dev_all_orig | C_spatial_grid_ridge_residual_on_A | 581 | 0.0338 | 0.0027 | 0.0924 | 0.0449 |
| foundationgeo | dev_heldout_cameras(av2 rear) | C_spatial_grid_ridge_residual_on_A | 96 | 0.0236 | 0.0141 | 0.0970 | 0.0855 |
| foundationgeo | dev_all_orig | D_depthpro2_focal | 581 | 0.0685 | 0.0202 | 0.1049 | 0.0482 |
| foundationgeo | dev_heldout_cameras(av2 rear) | D_depthpro2_focal | 96 | 0.0558 | 0.0310 | 0.0986 | 0.0850 |
| foundationgeo | dev_all_orig | E_A+D_linear | 581 | 0.0456 | 0.0016 | 0.0922 | 0.0464 |
| foundationgeo | dev_heldout_cameras(av2 rear) | E_A+D_linear | 96 | 0.0274 | 0.0193 | 0.0971 | 0.0851 |
| foundationgeo | dev_all_orig | E_A+D+pooled | 581 | 0.0322 | -0.0025 | 0.0909 | 0.0454 |
| foundationgeo | dev_heldout_cameras(av2 rear) | E_A+D+pooled | 96 | 0.0157 | 0.0028 | 0.0975 | 0.0859 |
| foundationgeo | dev_all_orig | E_A+pooled | 581 | 0.0323 | -0.0024 | 0.0910 | 0.0454 |
| foundationgeo | dev_heldout_cameras(av2 rear) | E_A+pooled | 96 | 0.0155 | 0.0027 | 0.0975 | 0.0859 |