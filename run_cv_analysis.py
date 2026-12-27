import sys,os,time,pickle; sys.path.insert(0,".")
import warnings; warnings.filterwarnings('ignore')
import sklearn
from pipeline_lib import *; from data_loading import *
import pipeline_lib as lib
from sklearn.model_selection import RepeatedStratifiedKFold
def mets(y,pb):
    pr=(pb>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,pr,labels=[0,1]).ravel()
    sp=tn/(tn+fp) if tn+fp else np.nan; se=tp/(tp+fn) if tp+fn else np.nan
    return dict(Accuracy=accuracy_score(y,pr),Precision=precision_score(y,pr,zero_division=0),Recall=se,Specificity=sp,
        BalAcc=np.nanmean([sp,se]),F1=f1_score(y,pr,zero_division=0),MCC=matthews_corrcoef(y,pr),
        AUC=roc_auc_score(y,pb),PRAUC=average_precision_score(y,pb),Brier=brier_score_loss(y,pb))
NREP=int(sys.argv[1]) if len(sys.argv)>1 else 4
res={}
for key,loader,ctc in [('ds1',load1,ClinicalCirrhosis),('ds2',load2,ClinicalDiagnosis)]:
    X,y=loader(); rows=[]; oof={}
    cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=NREP,random_state=RS)
    t0=time.time()
    for f,(tr,va) in enumerate(cv.split(X,y)):
        rep=f//5; ct=ctc()
        Xtr,Xva,ytr,yva=X.iloc[tr],X.iloc[va],y.iloc[tr],y.iloc[va]
        fitted={nm:p.fit(Xtr,ytr) for nm,p in build_models(key,ct).items()}
        pr={nm:proba(m,Xva,Xtr.columns) for nm,m in fitted.items()}
        pr['Voting']=np.mean([pr[n] for n in fitted],axis=0)
        with sklearn.config_context(transform_output='default'):
            sc=StackingClassifier([(n,clone(m)) for n,m in fitted.items()],final_estimator=RandomForestClassifier(100,random_state=RS,n_jobs=1),cv=2,passthrough=True).fit(Xtr,ytr)
            pr['Stacking']=proba(sc,Xva,Xtr.columns)
        Xbl,Xbv,ybl,ybv=train_test_split(Xtr,ytr,test_size=.2,random_state=RS,stratify=ytr)
        bl={n:clone(m).fit(Xbl,ybl) for n,m in fitted.items()}
        bm=LogisticRegression(max_iter=500).fit(np.column_stack([m.predict_proba(Xbv)[:,1] for m in bl.values()]),ybv)
        pr['Blending']=bm.predict_proba(np.column_stack([m.predict_proba(Xva)[:,1] for m in bl.values()]))[:,1]
        for nm,pb in pr.items():
            rows.append(dict(fold=f,rep=rep,Model=nm,**mets(yva,pb)))
            oof.setdefault((nm,rep),{})[tuple(va)]=pb
        print(key,'fold',f,round(time.time()-t0),'s',flush=True)
        pickle.dump((pd.DataFrame(rows),oof),open(f'results/cv_{key}.pkl','wb'))
    res[key]=pd.DataFrame(rows)
