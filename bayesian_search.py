"""Bayesian hyperparameter search (Optuna TPE) used for the fixed values in pipeline_lib.P.

Protocol: the cohort is split 80/20 (stratified, seed 42); the search sees the TRAINING
partition only. Every trial evaluates the whole pipeline (clinical features -> imputer ->
scaler -> SMOTE -> optional SelectKBest -> classifier) by stratified 5-fold CV inside the
training partition and maximises mean ROC-AUC. 30 trials per model, TPE seed 42,
MedianPruner(n_startup_trials=5, n_warmup_steps=3).

NOTE: the search is stochastic across library versions / parallel execution. The values that
produced all reported results are fixed in pipeline_lib.P and are not overwritten by this script.

Usage:  python bayesian_search.py [n_trials]      (default 30)
"""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import optuna, pandas as pd
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from pipeline_lib import *
from data_loading import load1, load2
optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 30

def make_clf(name, t):
    if name == 'KNN':
        return KNeighborsClassifier(n_neighbors=t.suggest_int('n_neighbors', 3, 15),
            weights=t.suggest_categorical('weights', ['uniform', 'distance']),
            metric=t.suggest_categorical('metric', ['euclidean', 'manhattan']))
    if name == 'SVC':
        kernel = t.suggest_categorical('kernel', ['rbf', 'linear'])
        return SVC(C=t.suggest_float('C', 0.01, 100, log=True),
            gamma=t.suggest_float('gamma', 1e-4, 1, log=True) if kernel == 'rbf' else 'scale',
            kernel=kernel, probability=True, random_state=RS)
    if name == 'MLP':
        n_layers = t.suggest_int('n_layers', 1, 3); width = t.suggest_int('layer_size', 32, 256)
        return MLPClassifier(hidden_layer_sizes=tuple([width] * n_layers),
            activation=t.suggest_categorical('activation', ['relu', 'tanh']),
            learning_rate_init=t.suggest_float('lr', 1e-4, 1e-2, log=True), max_iter=300, random_state=RS)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=t.suggest_int('n_estimators', 100, 500),
            max_depth=t.suggest_int('max_depth', 3, 20), min_samples_leaf=t.suggest_int('min_samples_leaf', 1, 8),
            max_features=t.suggest_categorical('max_features', ['sqrt', 'log2']), random_state=RS, n_jobs=1)
    if name == 'XGB':
        return XGBClassifier(n_estimators=t.suggest_int('n_estimators', 100, 500),
            max_depth=t.suggest_int('max_depth', 3, 10), learning_rate=t.suggest_float('lr', 0.005, 0.3, log=True),
            subsample=t.suggest_float('subsample', 0.6, 1.0), colsample_bytree=t.suggest_float('colsample', 0.6, 1.0),
            reg_alpha=t.suggest_float('alpha', 1e-5, 1.0, log=True), eval_metric='logloss', random_state=RS, n_jobs=1)
    if name == 'LGBM':
        return LGBMClassifier(n_estimators=t.suggest_int('n_estimators', 100, 500),
            max_depth=t.suggest_int('max_depth', 3, 15), learning_rate=t.suggest_float('lr', 0.005, 0.3, log=True),
            num_leaves=t.suggest_int('num_leaves', 20, 150), subsample=t.suggest_float('subsample', 0.6, 1.0),
            colsample_bytree=t.suggest_float('colsample', 0.6, 1.0), random_state=RS, verbosity=-1, n_jobs=1)

def search(name, Xtr, ytr, ct_cls):
    skf = StratifiedKFold(5, shuffle=True, random_state=RS)
    def objective(t):
        if t.suggest_categorical('selector', ['passthrough', 'selectkbest']) == 'selectkbest':
            sel = SelectKBest(mutual_info_classif, k=t.suggest_int('k', 5, max(6, Xtr.shape[1])))
        else:
            sel = 'passthrough'
        pipe = mkpipe(make_clf(name, t), sel, ct_cls())
        return cross_val_score(pipe, Xtr, ytr, cv=skf, scoring='roc_auc', n_jobs=1, error_score=0.0).mean()
    st = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RS),
                             pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    st.optimize(objective, n_trials=N_TRIALS)
    return st

rows = []
for key, loader, ct_cls in [('ds1', load1, ClinicalCirrhosis), ('ds2', load2, ClinicalDiagnosis)]:
    X, y = loader()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)   # test never used here
    for name in ['KNN', 'SVC', 'MLP', 'RF', 'XGB', 'LGBM']:
        st = search(name, Xtr, ytr, ct_cls)
        print(key, name, round(st.best_value, 4), st.best_params, flush=True)
        rows.append(dict(cohort=key, model=name, best_cv_auc=st.best_value, n_trials=len(st.trials), **st.best_params))
pd.DataFrame(rows).to_csv('results/bayes_search_best_params.csv', index=False)
