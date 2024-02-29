# nice nohup python3.7 -u xgb_run.py >> ./out/xgb_run.out &

import config as cfg
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
from sklearn import metrics
import datetime

import warnings
warnings.filterwarnings('ignore')


## Load data
def load_data(idp_name):
    print(f'Loading {idp_name} data')
    xtrain = pd.read_csv(f'{cfg.data_path}{idp_name}_xtrain.csv', index_col=0)
    xtest = pd.read_csv(f'{cfg.data_path}{idp_name}_xtest.csv', index_col=0)
    ytrain = pd.read_csv(f'{cfg.data_path}{idp_name}_ytrain.csv', index_col=0)
    ytest = pd.read_csv(f'{cfg.data_path}{idp_name}_ytest.csv', index_col=0)
    print(f'Loaded {len(xtrain)} training samples and {len(xtest)} test samples')

    # Create regression matrices
    dtrain = xgb.DMatrix(xtrain, ytrain, enable_categorical=True)
    dtest = xgb.DMatrix(xtest, ytest, enable_categorical=True)

    return dtrain, dtest, xtest, ytest


## Tune hyperparameters
def tune_2_params(dtrain, xgb_params, param1_name, param2_name, gridsearch_params, num_boost_round):
    print(f'Tuning {param1_name} and {param2_name}')
    print(f'Gridsearch params: {gridsearch_params}')
    # Define initial best params and MAE
    min_mae = float('Inf')
    best_params = None
    # Tune
    for param1, param2 in gridsearch_params:   
        # Update parameters
        xgb_params[param1_name] = param1
        xgb_params[param2_name] = param2
        # Run CV
        cv_results = xgb.cv(
            params=xgb_params,
            dtrain=dtrain,
            nfold=cfg.xgb_nfold,
            num_boost_round=num_boost_round,
            early_stopping_rounds=20,
            metrics={'mae'},
            seed=5
        ) 
        # Update best MAE
        mean_mae = cv_results['test-mae-mean'].min()
        boost_rounds = cv_results['test-mae-mean'].argmin()
        if boost_rounds > (num_boost_round-10):
            print(f'Used {boost_rounds} rounds, might want to increase num_boost_round')
        if mean_mae < min_mae:
            min_mae = mean_mae
            best_params = (param1, param2)
    print(f'\tBest params: {param1_name}={best_params[0]}, {param2_name}={best_params[1]}, MAE={min_mae}')
    return best_params[0], best_params[1]

def tune_1_param(dtrain, xgb_params, param_name, grid, num_boost_round):
    print(f'Tuning {param_name}')
    print(f'Grid: {grid}')
    # Define initial best params and MAE
    min_mae = float('Inf')
    best_param = None
    for param in grid:
        # Update parameter
        xgb_params[param_name] = param
        # Run CV
        cv_results = xgb.cv(
            xgb_params,
            dtrain,
            num_boost_round=num_boost_round,
            seed=5,
            nfold=cfg.xgb_nfold,
            metrics={'mae'},
            early_stopping_rounds=20
        )
        # Update best MAE
        mean_mae = cv_results['test-mae-mean'].min()
        boost_rounds = cv_results['test-mae-mean'].argmin()
        if boost_rounds > (num_boost_round-10):
            print(f'Used {boost_rounds} rounds, might want to increase num_boost_round')
        if mean_mae < min_mae:
            min_mae = mean_mae
            best_param = param
    print(f'\tBest param: {param_name}={best_param}, MAE={min_mae}')
    return best_param
    

def hyper_tune(dtrain, xgb_params=cfg.xgb_base_params):
    # Tune max_depth and min_child_weight
    gridsearch_params = [
        (max_depth, min_child_weight)
        for max_depth in cfg.xgb_max_depth
        for min_child_weight in cfg.xgb_min_child_weight
        ]
    tuned_max_depth, tuned_min_child_weight = tune_2_params(
        dtrain, xgb_params, 'max_depth', 'min_child_weight', gridsearch_params, 500
        )
    # Fine-tune max_depth and min_child_weight with updated grid
    gridsearch_params = [
        (max_depth, min_child_weight)
        for max_depth in [tuned_max_depth-1, tuned_max_depth, tuned_max_depth+1]
        for min_child_weight in [tuned_min_child_weight-1, tuned_min_child_weight, tuned_min_child_weight+1]
    ]
    best_max_depth, best_min_child_weight = tune_2_params(
        dtrain, xgb_params, 'max_depth', 'min_child_weight', gridsearch_params, 500
        )
    # Update xgb_params with best params
    xgb_params['max_depth'] = best_max_depth
    xgb_params['min_child_weight'] = best_min_child_weight

    # Tune subsample and colsample
    gridsearch_params = [
        (subsample, colsample)
        for subsample in cfg.xgb_subsample
        for colsample in cfg.xgb_colsample
    ]
    tuned_subsample, tuned_colsample = tune_2_params(
        dtrain, xgb_params, 'subsample', 'colsample_bytree', gridsearch_params, 500
        )
    # Fine-tune max_depth and min_child_weight with updated grid
    gridsearch_params = [
        (subsample, colsample)
        for subsample in [tuned_subsample-0.05, tuned_subsample, tuned_subsample+0.05]
        for colsample in [tuned_colsample-0.05, tuned_colsample, tuned_colsample+0.05]
    ]
    best_subsample, best_colsample = tune_2_params(
        dtrain, xgb_params, 'subsample', 'colsample_bytree', gridsearch_params, 500
        )
    # Update xgb_params with best params
    xgb_params['subsample'] = best_subsample
    xgb_params['colsample_bytree'] = best_colsample

    # Tune alpha
    best_alpha = tune_1_param(
        dtrain, xgb_params, 'alpha', cfg.xgb_alpha_grid, 500
        )
    # Update xgb_params with best param
    xgb_params['alpha'] = best_alpha

    # Tune eta
    best_eta = tune_1_param(
        dtrain, xgb_params, 'eta', cfg.xgb_eta_grid, 10000
        )
    # Update xgb_params with best param
    xgb_params['eta'] = best_eta

    # Train model with tuned parameters to determine num_boost_round
    xgb_cv = xgb.cv(
        params=xgb_params,
        dtrain=dtrain,
        nfold=cfg.xgb_nfold,
        num_boost_round=10000,
        early_stopping_rounds=50,
        metrics={'mae'},
        seed=5
        )
    
    final_num_boost_round = len(xgb_cv)

    return xgb_params, final_num_boost_round


## Train final model on full training set and test it on test set
def final_pred(dtrain, dtest, xgb_params, num_boost_round, ytest, idp_name, out_path=cfg.out_res_path):
    print('Training final model')
    xgb_model = xgb.train(
        params=xgb_params,
        dtrain=dtrain,
        num_boost_round=num_boost_round
        )
    xgb_ypred = xgb_model.predict(dtest)
    # Print metrics
    print('\tMAE =', metrics.mean_absolute_error(ytest, xgb_ypred))
    print('\tRMSE =', np.sqrt(metrics.mean_squared_error(ytest, xgb_ypred)))
    print('\tMean absolute percentage error =', metrics.mean_absolute_percentage_error(ytest, xgb_ypred))
    print('\tR2 =', metrics.r2_score(ytest, xgb_ypred))
    # Save metrics as .csv
    metrics_df = pd.DataFrame({'Model': 'XGBoost',
                               'Features': idp_name,
                               'MAE': metrics.mean_absolute_error(ytest, xgb_ypred), 
                               'R2': metrics.r2_score(ytest, xgb_ypred)}, index=[0])
    metrics_df.to_csv(f'{out_path}{idp_name}_xgb_mae_r2.csv', index=False)
    # Save true and predicted age as .csv
    true_pred_df = pd.DataFrame({'true_age': ytest[cfg.target].values, 'pred_age': xgb_ypred})
    true_pred_df.to_csv(f'{out_path}{idp_name}_xgb_true_pred.csv', index=False)
    print(f'Saved {idp_name} results to {out_path}{idp_name}_xgb_mae_r2.csv and '
          f'{out_path}{idp_name}_xgb_true_pred.csv')

    return xgb_model


## Feature importance using SHAP method
def plot_feat_imp(xgb_model, idp_name, xtest, out_path=cfg.out_fig_path):
    # Built-in gain method
    xgb.plot_importance(xgb_model, importance_type='gain', xlabel='Gain', show_values=False, max_num_features=20)
    plt.tight_layout()
    plt.savefig(f'{out_path}{idp_name}_xgb_feat_imp_gain.pdf')
    plt.close()
    # SHAP method
    explainer = shap.Explainer(xgb_model)
    shap_values = explainer(xtest)
    shap.plots.beeswarm(shap_values, max_display=20)
    plt.tight_layout()
    plt.savefig(f'{out_path}{idp_name}_xgb_feat_imp_shap.pdf')
    plt.close()
    print(f'Saved {idp_name} feature importance plots to {out_path}')


## Run
def run_xgb(idp_name, feature_importance):
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    dtrain, dtest, xtest, ytest = load_data(idp_name)
    final_xgb_params, final_num_boost_round = hyper_tune(dtrain)
    xgb_model = final_pred(dtrain, dtest, final_xgb_params, final_num_boost_round, ytest, idp_name)
    if feature_importance:
        plot_feat_imp(xgb_model, idp_name, xtest)
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))


if __name__ == '__main__':
    run_xgb('ret_pre_lvs', feature_importance=True)
    run_xgb('ret_age_cls_lvs', feature_importance=True)
    run_xgb('ret_pre_123pcs', feature_importance=True)
    run_xgb('ret_age_cls_123pcs', feature_importance=True)
    run_xgb('ret_pre_17pcs', feature_importance=True)
    run_xgb('ret_age_cls_17pcs', feature_importance=True)
    run_xgb('exp_123', feature_importance=True)
    run_xgb('exp_17', feature_importance=True)
    print('END OF SCRIPT\n')
