import sys,os,time,pickle; sys.path.insert(0,".")
import warnings; warnings.filterwarnings('ignore')
from pipeline_lib import *; from data_loading import *
import pipeline_lib as lib
from imblearn.over_sampling import SMOTE
UN={'KNN':lambda:KNeighborsClassifier(n_neighbors=1),
    'SVC':lambda:SVC(kernel='rbf',C=100.0,probability=True,random_state=RS),
    'MLP':lambda:MLPClassifier(hidden_layer_sizes=(200,200),max_iter=500,random_state=RS),
    'RF':lambda:RandomForestClassifier(n_estimators=100,random_state=RS,n_jobs=1)}
def tuned(key,nm):
    p=lib.P[key][nm]; c={'KNN':KNeighborsClassifier,'SVC':SVC,'MLP':MLPClassifier,'RF':RandomForestClassifier}[nm]
    return c(**p)
def sel_of(key,nm): return lib.get_sel(key,nm)
def make(key,reg,nm):
    clf=UN[nm]() if reg=='unreg' else tuned(key,nm)
    sel=('passthrough' if reg=='unreg' else sel_of(key,nm))
    return Pipeline([('sel',sel),('clf',clf)]) if False else ImbPipeline([('sel',sel),('clf',clf)])
def evalset(models,Xtr,ytr,Xte,yte):
    fit={n:m.fit(Xtr,ytr) for n,m in models.items()}
    pr={n:m.predict_proba(Xte)[:,1] for n,m in fit.items()}
    pr['Voting']=np.mean(list(pr.values()),axis=0)
    Xbl,Xbv,ybl,ybv=train_test_split(Xtr,ytr,test_size=.2,random_state=RS,stratify=ytr)
    bl={n:clone(m).fit(Xbl,ybl) for n,m in models.items()}
    bm=LogisticRegression(max_iter=500).fit(np.column_stack([m.predict_proba(Xbv)[:,1] for m in bl.values()]),ybv)
    pr['Blending']=bm.predict_proba(np.column_stack([m.predict_proba(Xte)[:,1] for m in bl.values()]))[:,1]
    out={}
    for n,pb in pr.items():
        p=(pb>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(yte,p,labels=[0,1]).ravel()
        out[n]=dict(Accuracy=accuracy_score(yte,p),BalAcc=(tn/(tn+fp)+tp/(tp+fn))/2,Spec=tn/(tn+fp),Sens=tp/(tp+fn),AUC=roc_auc_score(yte,pb))
    return out
rows=[]; t0=time.time(); NS=int(sys.argv[1]) if len(sys.argv)>1 else 10
for key,loader,ctc in [('ds1',load1,ClinicalCirrhosis),('ds2',load2,ClinicalDiagnosis)]:
    X,y=loader(); yv=y.values; n=len(X); idx=np.arange(n)
    for seed in range(NS):
        tr,te=train_test_split(idx,test_size=.2,random_state=seed,stratify=yv)
        ytr,yte=yv[tr],yv[te]
        for reg in ['tuned','unreg']:
            # S0: fully clean (preprocessing + SMOTE inside train only)
            ct=ctc()
            mods={nm:(mkpipe(UN[nm](),'passthrough',ct) if reg=='unreg' else build_models(key,ctc())[nm]) for nm in UN}
            r=evalset(mods,X.iloc[tr],ytr,X.iloc[te],yte)
            for m,v in r.items(): rows.append(dict(ds=key,seed=seed,reg=reg,scen='S0 clean',Model=m,**v))
            # preprocessing fitted on ALL data
            pre=ImbPipeline([('ct',ctc()),('imp',SimpleImputer(strategy='mean')),('sc',MinMaxScaler())])
            Xp=np.asarray(pre.fit_transform(X)); Xtrp,Xtep=Xp[tr],Xp[te]
            # S1: preprocessing leak only; SMOTE on train only
            Xs,ys=SMOTE(random_state=RS).fit_resample(Xtrp,ytr)
            r=evalset({nm:make(key,reg,nm) for nm in UN},Xs,ys,Xtep,yte)
            for m,v in r.items(): rows.append(dict(ds=key,seed=seed,reg=reg,scen='S1 prep-leak',Model=m,**v))
            # S2: S1 + SMOTE on ALL data before split (test patients' originals removed from train)
            Xg,yg=SMOTE(random_state=RS).fit_resample(Xp,yv)
            keep=np.ones(len(Xg),bool); keep[te]=False
            r=evalset({nm:make(key,reg,nm) for nm in UN},Xg[keep],yg[keep],Xtep,yte)
            for m,v in r.items(): rows.append(dict(ds=key,seed=seed,reg=reg,scen='S2 +global SMOTE',Model=m,**v))
            # S3: S1 + random oversampling (duplicates) on ALL data before split
            rng=np.random.RandomState(seed); cls,cnt=np.unique(yv,return_counts=True); mn=cls[np.argmin(cnt)]
            mi=np.flatnonzero(yv==mn); extra=rng.choice(mi,size=cnt.max()-cnt.min(),replace=True)
            tri=np.concatenate([tr,extra])
            r=evalset({nm:make(key,reg,nm) for nm in UN},Xp[tri],yv[tri],Xtep,yte)
            for m,v in r.items(): rows.append(dict(ds=key,seed=seed,reg=reg,scen='S3 +global random-OS',Model=m,**v))
        print(key,'seed',seed,round(time.time()-t0),'s',flush=True)
        pd.DataFrame(rows).to_csv('results/leak_results.csv',index=False)
