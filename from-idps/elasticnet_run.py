# nice nohup python3.7 -u elasticnet_run.py --target --no_covar >> ./out/elasticnet_run.out &
# --target: age, sex, VD_orig_artery, tau1_artery
# --no_covar: models with only IDPs as features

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
from sklearn.linear_model import ElasticNetCV, LogisticRegressionCV
from sklearn import metrics
import matplotlib.pyplot as plt
import datetime

import warnings
warnings.filterwarnings('ignore')

# Parse arguments
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--target', type=str, default='age', help='Target variable: age, sex, VD_orig_artery, tau1_artery')
parser.add_argument('--no_covar', action='store_true', help='Include only target and IDPs')
args = parser.parse_args()

## Load data
def load_data(idp_name):
    print(f'Loading {idp_name} data with target {args.target}')
    if args.no_covar:
        xtrain = pd.read_csv(f'{cfg.data_path}{idp_name}_tgt_{args.target}_xtrain_no_covar.csv', index_col=0)
        xtest = pd.read_csv(f'{cfg.data_path}{idp_name}_tgt_{args.target}_xtest_no_covar.csv', index_col=0)
        ytrain = pd.read_csv(f'{cfg.data_path}{idp_name}_tgt_{args.target}_ytrain_no_covar.csv', index_col=0)
        ytest = pd.read_csv(f'{cfg.data_path}{idp_name}_tgt_{args.target}_ytest_no_covar.csv', index_col=0)
    else:
        xtrain = pd.read_csv(f'{cfg.data_path}{idp_name}_tgt_{args.target}_xtrain.csv', index_col=0)
        xtest = pd.read_csv(f'{cfg.data_path}{idp_name}_tgt_{args.target}_xtest.csv', index_col=0)
        ytrain = pd.read_csv(f'{cfg.data_path}{idp_name}_tgt_{args.target}_ytrain.csv', index_col=0)
        ytest = pd.read_csv(f'{cfg.data_path}{idp_name}_tgt_{args.target}_ytest.csv', index_col=0)
    print(f'Loaded {len(xtrain)} training samples and {len(xtest)} test samples')
    
    return xtrain, xtest, ytrain, ytest

## Handle NaNs (impute or drop)
def handle_nans(xtrain, xtest, ytrain, ytest, impute=False):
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

    return xtrain, xtest, ytrain, ytest

## ElasticNetCV
def encv(idp_name, xtrain, xtest, ytrain, ytest,
         l1_ratios=cfg.encv_l1_ratios,
         alphas=cfg.encv_alphas,
         max_iter=cfg.encv_max_iter,
         tol=cfg.encv_tol,
         cv=cfg.encv_cv,
         n_jobs=cfg.encv_n_jobs,
         out_path=cfg.out_res_path):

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
    print('Naive model MAE =', np.mean(np.abs(np.mean(ytest[args.target]) - ytest[args.target].values)))
    print('MSE =', metrics.mean_squared_error(ytest, ypred))
    print('RMSE =', np.sqrt(metrics.mean_squared_error(ytest, ypred)))
    print('Mean absolute percentage error =', metrics.mean_absolute_percentage_error(ytest, ypred))

    # Save result table and true/predicted target as .csv
    df = pd.DataFrame({'Model': 'ElasticNet', 'Features': idp_name, 'MAE': mae, 'R2': r2}, index=[0])
    df.to_csv(f'{out_path}{idp_name}_tgt_{args.target}_encv_metrics.csv', index=False)
    df2 = pd.DataFrame({'true_'+args.target: ytest[args.target], 'pred_'+args.target: ypred})
    df2.to_csv(f'{out_path}{idp_name}_tgt_{args.target}_encv_true_pred.csv', index=False)
    print(f'Saved {idp_name} results to {out_path}{idp_name}_tgt_{args.target}_encv_metrics.csv and '
          f'{out_path}{idp_name}_tgt_{args.target}_encv_true_pred.csv')
    
    return model, 'encv'

## LogisticRegressionCV
def lrcv(idp_name, xtrain, xtest, ytrain, ytest,
         Cs=cfg.lrcv_cs,
         l1_ratios=cfg.lrcv_l1_ratios,
         cv=cfg.lrcv_cv,
         n_jobs=cfg.lrcv_n_jobs,
         penalty='elasticnet',
         solver='saga',
         max_iter=cfg.lrcv_max_iter,
         tol=cfg.lrcv_tol,
         out_path=cfg.out_res_path):

    # Fit model
    print('Fitting LogisticRegressionCV model')
    model = LogisticRegressionCV(Cs=Cs, l1_ratios=l1_ratios, cv=cv, n_jobs=n_jobs,
                                 penalty=penalty, solver=solver, 
                                 max_iter=max_iter, tol=tol, random_state=5)
    model.fit(xtrain, ytrain)
    print('C =', model.C_) # chosen C
    print('l1_ratio =', model.l1_ratio_) # chosen l1_ratio (0=Ridge, 1=Lasso)
    print('n_iter =', model.n_iter_) # number of iterations to reach specified tol for optimal C

    # Predict
    ypred = model.predict(xtest)

    # Evaluate
    print('Evaluating model')
    auroc = metrics.roc_auc_score(ytest, ypred)
    acc = metrics.accuracy_score(ytest, ypred)
    f1 = metrics.f1_score(ytest, ypred)
    print('AUROC =', auroc)
    print('Accuracy =', acc)
    print('F1 =', f1)
    print('Naive model accuracy =', np.mean(ytest[args.target] == np.argmax(np.bincount(ytest[args.target]))))

    # Plot ROC curve
    fig = plt.figure(figsize=(4,4))
    fpr, tpr, _ = metrics.roc_curve(ytest, ypred)
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('ROC curve')
    plt.tight_layout()
    plt.savefig(f'{cfg.out_fig_path}{idp_name}_tgt_{args.target}_lrcv_roc_curve.pdf')
    plt.close(fig)
    print(f'Saved ROC curve to {cfg.out_fig_path}{idp_name}_tgt_{args.target}_lrcv_roc_curve.pdf')

    # Save result table and true/predicted target as .csv
    df = pd.DataFrame({'Model': 'LogisticRegression', 'Features': idp_name, 'AUROC': auroc, 'Accuracy': acc, 'F1': f1}, index=[0])
    df.to_csv(f'{out_path}{idp_name}_tgt_{args.target}_lrcv_metrics.csv', index=False)
    df2 = pd.DataFrame({'true_'+args.target: ytest[args.target], 'pred_'+args.target: ypred})
    df2.to_csv(f'{out_path}{idp_name}_tgt_{args.target}_lrcv_true_pred.csv', index=False)
    print(f'Saved {idp_name} results to {out_path}{idp_name}_tgt_{args.target}_lrcv_metrics.csv and '
          f'{out_path}{idp_name}_tgt_{args.target}_lrcv_true_pred.csv')

    return model, 'lrcv'


## Feature importance
def plot_feat_imp(xtrain, idp_name, model, model_name, out_path=cfg.out_fig_path):
    fig = plt.figure(figsize=(len(xtrain.columns)/6,4))
    coef = model.coef_ if model_name == 'encv' else model.coef_[0]
    plt.bar(xtrain.columns, coef)
    plt.title('Feature importance')
    plt.xticks(rotation=90)
    plt.xlim(-0.5,len(xtrain.columns)-0.5)
    plt.ylim(model.coef_.min()-0.1, model.coef_.max()+0.1)
    plt.ylabel('Coefficient')
    plt.tight_layout()
    plt.savefig(f'{out_path}{idp_name}_tgt_{args.target}_{model_name}_feat_imp.pdf')
    plt.close(fig)
    print(f'Saved feature importance plot to {out_path}{idp_name}_tgt_{args.target}_{model_name}_feat_imp.pdf')
    

## Run
def run_encv(idp_name, impute, feature_importance):
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    xtrain_raw, xtest_raw, ytrain_raw, ytest_raw = load_data(idp_name)
    xtrain, xtest, ytrain, ytest = handle_nans(xtrain_raw, xtest_raw, ytrain_raw, ytest_raw, impute=impute)
    if args.target in ['age', 'VD_orig_artery', 'tau1_artery']: # can add other continuous targets
        model, model_name = encv(idp_name, xtrain, xtest, ytrain, ytest)
    elif args.target in ['sex']: # can add other binary targets
        model, model_name = lrcv(idp_name, xtrain, xtest, ytrain, ytest)
    if feature_importance:
        plot_feat_imp(xtrain, idp_name, model, model_name)
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))


if __name__ == '__main__':
    run_encv('ret_pre_lvs', impute=True, feature_importance=False)
    run_encv('ret_pre_123pcs', impute=True, feature_importance=True)
    run_encv('ret_pre_30pcs', impute=True, feature_importance=True)
    run_encv('ret_pre_17pcs', impute=True, feature_importance=True)
    run_encv('ret_age_cls_lvs', impute=True, feature_importance=False)
    run_encv('ret_age_cls_123pcs', impute=True, feature_importance=True)
    run_encv('ret_age_cls_17pcs', impute=True, feature_importance=True)
    run_encv('exp_123', impute=True, feature_importance=True)
    run_encv('exp_17', impute=True, feature_importance=True)
