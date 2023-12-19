## RUN THIS WITH PYTHON 3.7
# nice nohup python3.7 xgb_run.py <df> <target_array> <features_array> <outdir>

import sys
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn import metrics

import warnings
warnings.filterwarnings('ignore')


# Preprocess data for xgb
def xgb_data_prep(df, features, target, test_size, seed):
    # Drop NaNs on target data
    df.dropna(subset=[target], inplace=True)
    print(f'Sample size after removing missing {target} values: {len(df)}')
    # Extract feature and target arrays
    x, y = df[features], df[target]
    # Train-test split
    xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=test_size, random_state=seed)
    # Create regression matrices
    dtrain = xgb.DMatrix(xtrain, ytrain, enable_categorical=True)
    dtest = xgb.DMatrix(xtest, ytest, enable_categorical=True)
    return dtrain, dtest, ytest

# Tune hyperparameters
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
            nfold=5,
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
            nfold=5,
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
    

def xgb_hyper_tune(dtrain, xgb_params):
    # Tune max_depth and min_child_weight
    gridsearch_params = [
        (max_depth, min_child_weight)
        for max_depth in range(3,10,2)
        for min_child_weight in range(1,6,2)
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
        for subsample in [0.65, 0.75, 0.85, 0.95]
        for colsample in [0.65, 0.75, 0.85, 0.95]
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
    grid = [1e-4, 1e-2, 0.1, 1, 10, 100, 200]
    best_alpha = tune_1_param(
        dtrain, xgb_params, 'alpha', grid, 500
        )
    # Update xgb_params with best param
    xgb_params['alpha'] = best_alpha

    # Tune eta
    grid = [0.3, 0.1, 0.01, 0.001]
    best_eta = tune_1_param(
        dtrain, xgb_params, 'eta', grid, 10000
        )
    # Update xgb_params with best param
    xgb_params['eta'] = best_eta

    # Train model with tuned parameters to determine num_boost_round
    xgb_cv = xgb.cv(
        params=xgb_params,
        dtrain=dtrain,
        nfold=5,
        num_boost_round=10000,
        early_stopping_rounds=50,
        metrics={'mae'},
        seed=5
        )
    
    final_num_boost_round = len(xgb_cv)

    return xgb_params, final_num_boost_round


# Train final model on full training set and test it on test set
def xgb_final_pred(dtrain, dtest, xgb_params, num_boost_round, ytest, target):
    print('Training final model')
    xgb_model = xgb.train(
        params=xgb_params,
        dtrain=dtrain,
        num_boost_round=num_boost_round
        )
    xgb_ypred = xgb_model.predict(dtest)
    # Print metrics
    print('\tMAE =', metrics.mean_absolute_error(ytest, xgb_ypred))
    print('\tNaive model MAE =', np.mean(np.abs(np.mean(ytest) - ytest.values)))
    print('\tRMSE =', np.sqrt(metrics.mean_squared_error(ytest, xgb_ypred)))
    print('\tMean absolute percentage error =', metrics.mean_absolute_percentage_error(ytest, xgb_ypred))
    print('\tR2 =', metrics.r2_score(ytest, xgb_ypred))
    return xgb_ypred


# Global parameters
test_size = 0.25
seed = 5
# Baseline xgb parameters
xgb_params = {'objective': 'reg:squarederror', # loss function
              'tree_method': 'gpu_hist', # run on GPU
              'eta': 0.1, # learning rate
              'gamma': 0, # min loss reduction required to continue
              'max_depth': 5, # of a tree, keep within [3,10] range to prevent overfitting
              'min_child_weight': 1, # min sum of weights in child leaf to continue
              'subsample': 0.8, # row subsampling to prevent overfitting
              'colsample_bytree': 0.8 # column subsampling (proportion of columns to use)
              }

# Loop through striatum iron variables
xgb_result_table = []
for target in iron:
    dtrain, dtest, ytest = xgb_data_prep(df, features, target, test_size, seed)
    final_xgb_params, final_num_boost_round = xgb_hyper_tune(dtrain, xgb_params)
    xgb_ypred = xgb_final_pred(dtrain, dtest, final_xgb_params, final_num_boost_round, ytest, target)
    xgb_result_table.append({'Target': target,
                             'Features': 'smoking_7_covariates',
                             'MAE': metrics.mean_absolute_error(ytest, xgb_ypred), 
                             'R2': metrics.r2_score(ytest, xgb_ypred)})
    
## ONE TARGET AT A TIME (NO FOR LOOP)
## SAVE RESULT TABLE
## FEATURE IMPORTANCE PLOT
## PERFORMANCE PLOTS