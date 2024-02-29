# nice nohup python3.7 -u elasticnet_run.py >> ./out/elasticnet_run.out &

'''
Description
- Load preprocessed xtrain, xtest, ytrain, ytest
- Opt. impute missing xtrain and xtest values, else drop NaNs
- Fit ElasticNetCV model
- Save result table and opt. feature importance plot
'''

import config as cfg
import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNetCV
from sklearn import metrics
import matplotlib.pyplot as plt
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
    
    return xtrain, xtest, ytrain, ytest


## Run ElasticNetCV
def encv(xtrain, xtest, ytrain, ytest,
         l1_ratios=cfg.encv_l1_ratios,
         alphas=cfg.encv_alphas,
         max_iter=cfg.encv_max_iter,
         tol=cfg.encv_tol,
         cv=cfg.encv_cv,
         n_jobs=cfg.encv_n_jobs,
         impute=False):
    if impute:
        # Impute missing values
        print('Imputing missing values using mean')
        for col in xtrain.columns:
            xtrain.loc[xtrain[col].isna(), col] = np.mean(xtrain[col])
        for col in xtest.columns:
            xtest.loc[xtest[col].isna(), col] = np.mean(xtest[col])
        print(f'Imputed {np.isnan(xtrain).sum().sum()} missing values in xtrain '
              f'and {np.isnan(xtest).sum().sum()} missing values in xtest')
    else:
        # Drop NaNs
        print('Dropping NaNs')
        xtrain.dropna(inplace=True)
        xtest.dropna(inplace=True)
        ytrain = ytrain.loc[xtrain.index]
        ytest = ytest.loc[xtest.index]
        print(f'Dropped {len(xtrain)-len(xtrain.dropna())} NaNs in xtrain '
              f'and {len(xtest)-len(xtest.dropna())} NaNs in xtest')
        print(f'New sample size: {len(xtrain)} training samples and {len(xtest)} test samples')
    
    # Make sure no NaNs left
    assert np.isnan(xtrain).sum().sum() == 0
    assert np.isnan(xtest).sum().sum() == 0
    assert np.isnan(ytrain).sum().sum() == 0
    assert np.isnan(ytest).sum().sum() == 0

    # Fit model
    print('Fitting ElasticNetCV model')
    model = ElasticNetCV(l1_ratio=l1_ratios, alphas=alphas, max_iter=max_iter, 
                         tol=tol, cv=cv, n_jobs=n_jobs, random_state=5)
    model.fit(xtrain, ytrain)
    print('alpha =', model.alpha_) # chosen alpha
    print('l1_ratio =', model.l1_ratio_) # chosen l1_ratio (0=Ridge, 1=Lasso)
    print('n_iter =', model.n_iter_) # number of iterations to reach specified tol for optimal alpha

    # Predict
    ypred = model.predict(xtest)

    # Evaluate
    print('Evaluating model')
    mae = metrics.mean_absolute_error(ytest, ypred)
    r2 = metrics.r2_score(ytest, ypred)
    print('MAE =', mae)
    print('R2 =', r2)
    print('Naive model MAE =', np.mean(np.abs(np.mean(ytest[cfg.target]) - ytest[cfg.target].values)))
    print('MSE =', metrics.mean_squared_error(ytest, ypred))
    print('RMSE =', np.sqrt(metrics.mean_squared_error(ytest, ypred)))
    print('Mean absolute percentage error =', metrics.mean_absolute_percentage_error(ytest, ypred))
    
    return model, mae, r2, ytest[cfg.target].values, ypred


## Save result table and true age/predicted age as .csv
def save_results(idp_name, mae, r2, ytest, ypred, out_path=cfg.out_res_path):
    df = pd.DataFrame({'Model': 'ElasticNet', 'Features': idp_name, 'MAE': mae, 'R2': r2}, index=[0])
    df.to_csv(f'{out_path}{idp_name}_encv_mae_r2.csv', index=False)
    df2 = pd.DataFrame({'true_age': ytest, 'pred_age': ypred})
    df2.to_csv(f'{out_path}{idp_name}_encv_true_pred.csv', index=False)
    print(f'Saved {idp_name} results to {out_path}{idp_name}_encv_mae_r2.csv and '
          f'{out_path}{idp_name}_encv_true_pred.csv')


## Feature importance
def plot_feat_imp(xtrain, idp_name, model, out_path=cfg.out_fig_path):
    fig = plt.figure(figsize=(len(xtrain.columns)/8,5))
    plt.bar(xtrain.columns, model.coef_)
    plt.title('Feature importance')
    plt.xticks(rotation=90)
    plt.xlim(-0.5,len(xtrain.columns)-.5)
    plt.ylim(model.coef_.min()-0.1, model.coef_.max()+0.1)
    plt.ylabel('Coefficient')
    plt.tight_layout()
    plt.savefig(f'{out_path}{idp_name}_encv_feat_imp.pdf')
    plt.close(fig)
    print(f'Saved {idp_name} feature importance plot to {out_path}{idp_name}_encv_feat_imp.pdf')
    

## Run
def run_encv(idp_name, impute, feature_importance):
    print(f'\nStart: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}')
    xtrain, xtest, ytrain, ytest = load_data(idp_name)
    model, mae, r2, ytest, ypred = encv(xtrain, xtest, ytrain, ytest, impute=impute)
    save_results(idp_name, mae, r2, ytest, ypred)
    if feature_importance:
        plot_feat_imp(xtrain, idp_name, model)
    print(f'End: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}')


if __name__ == '__main__':
    run_encv('ret_pre_lvs', impute=True, feature_importance=False)
    run_encv('ret_age_cls_lvs', impute=True, feature_importance=False)
    run_encv('ret_pre_123pcs', impute=True, feature_importance=True)
    run_encv('ret_age_cls_123pcs', impute=True, feature_importance=True)
    run_encv('ret_pre_17pcs', impute=True, feature_importance=True)
    run_encv('ret_age_cls_17pcs', impute=True, feature_importance=True)
    run_encv('exp_123', impute=True, feature_importance=True)
    run_encv('exp_17', impute=True, feature_importance=True)
    print('END OF SCRIPT\n')
