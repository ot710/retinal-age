#! /bin/bash
# nice nohup bash quick_run.sh &
# Running ElasticNet for all IDPs as targets
idps=("mean_angle_taa" "mean_angle_tva" "tau1_vein" "ratio_AV_DF" "eq_CRAE" "ratio_CRAE_CRVE" "D_A_std" "D_V_std" "eq_CRVE" "ratio_VD" "bifurcations" "VD_orig_vein" "medianDiameter_artery" "medianDiameter_vein" "ratio_AV_medianDiameter")

for idp in "${idps[@]}"
do
    echo "Running $idp"
    nice nohup python3.7 -u elasticnet_run.py --target $idp --no_covar >> ./out/elasticnet_run.out &
    wait
    echo "Done with $idp"
done