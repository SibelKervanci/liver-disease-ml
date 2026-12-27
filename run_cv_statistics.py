import sys,pickle; sys.path.insert(0,".")
import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,confusion_matrix,accuracy_score
from statsmodels.stats.multitest import multipletests
from data_loading import *
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
ORDER=['KNN','SVC','MLP','RF','XGB','LGBM','Voting','Stacking','Blending']
out=open('results/stats_out.txt','w')
def P(*a):
    s=' '.join(str(x) for x in a); print(s); out.write(s+'\n')
for key,loader in [('ds1',load1),('ds2',load2)]:
    df,oof=pickle.load(open(f'results/cv_{key}.pkl','rb')); X,y=loader(); yv=y.values
    nf=df.fold.nunique(); P(f'\n===== {key.upper()}  folds={nf} (5-fold x {nf//5} repeats), n={len(y)}')
    g=df.groupby('Model')[['Accuracy','BalAcc','Specificity','Recall','F1','MCC','AUC','Brier']].agg(['mean','std']).loc[ORDER]
    t=pd.DataFrame({m:g[m]['mean'].round(3).astype(str)+'±'+g[m]['std'].round(3).astype(str) for m in ['Accuracy','BalAcc','Specificity','Recall','F1','MCC','AUC']})
    P(t.to_string())
    for metric in ['AUC','Accuracy']:
        W=df.pivot(index='fold',columns='Model',values=metric)[ORDER]
        fr=stats.friedmanchisquare(*[W[c] for c in ORDER]); P(f'Friedman {metric}: chi2={fr.statistic:.2f}, df={len(ORDER)-1}, p={fr.pvalue:.4g}')
        rk=W.rank(axis=1,ascending=False).mean().round(2); P('mean ranks:',rk.to_dict())
        rows=[]
        for c in ORDER[:-1]:
            d=(W['Blending']-W[c]).values
            try: pw=stats.wilcoxon(d).pvalue
            except Exception: pw=1.0
            k=len(d); tt=d.mean()/np.sqrt((1/k+0.25)*d.var(ddof=1)) if d.var(ddof=1)>0 else 0
            pn=2*stats.t.sf(abs(tt),k-1)
            rows.append((c,d.mean(),pw,pn))
        r=pd.DataFrame(rows,columns=['vs','mean_diff(Blend-other)','p_wilcoxon','p_NadeauBengio'])
        r['p_wilcoxon_Holm']=multipletests(r.p_wilcoxon,method='holm')[1]; r['p_NB_Holm']=multipletests(r.p_NadeauBengio,method='holm')[1]
        P(f'Blending vs others ({metric}):'); P(r.round(4).to_string(index=False))
    # calibration of Blending OOF (per repeat) + subgroups
    cal=[];sg={}
    reps=sorted(df.rep.unique())
    X_=X.reset_index(drop=True)
    sub={}
    if key=='ds1':
        sub={'Female':X_.Sex_F==1,'Male':X_.Sex_M==1,'Age<median':X_.Age_Yr<X_.Age_Yr.median(),'Age>=median':X_.Age_Yr>=X_.Age_Yr.median(),
             'Bilirubin>=Q3':X_.Bilirubin>=X_.Bilirubin.quantile(.75),'Bilirubin<Q3':X_.Bilirubin<X_.Bilirubin.quantile(.75),
             'Copper>=Q3':X_.Copper>=X_.Copper.quantile(.75),'Copper<Q3':X_.Copper<X_.Copper.quantile(.75)}
    else:
        sub={'Female':X_.Gender_Female==1,'Male':X_.Gender_Male==1,'Age<median':X_.Age<X_.Age.median(),'Age>=median':X_.Age>=X_.Age.median(),
             'TB>=Q3':X_.TB>=X_.TB.quantile(.75),'TB<Q3':X_.TB<X_.TB.quantile(.75)}
    rows=[]
    for rep in reps:
        p=np.zeros(len(yv))
        for idx,pb in oof[('Blending',rep)].items(): p[list(idx)]=pb
        lg=np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
        lr=LogisticRegression(C=1e6,max_iter=1000).fit(lg.reshape(-1,1),yv)
        bins=np.linspace(0,1,11); b=np.digitize(p,bins[1:-1]); ece=sum((b==i).mean()*abs(p[b==i].mean()-yv[b==i].mean()) for i in range(10) if (b==i).any())
        br=np.mean((p-yv)**2); bss=1-br/(yv.mean()*(1-yv.mean()))
        cal.append(dict(slope=lr.coef_[0,0],intercept=lr.intercept_[0],ECE=ece,Brier=br,BSS=bss,AUC=roc_auc_score(yv,p)))
        for nm,m in sub.items():
            m=m.values; yy=yv[m]; pp=p[m]; pr=(pp>=.5).astype(int)
            tn,fp,fn,tp=confusion_matrix(yy,pr,labels=[0,1]).ravel()
            rows.append(dict(rep=rep,Subgroup=nm,n=int(m.sum()),n_pos=int(yy.sum()),n_neg=int((1-yy).sum()),Acc=accuracy_score(yy,pr),
                Sens=tp/(tp+fn) if tp+fn else np.nan,Spec=tn/(tn+fp) if tn+fp else np.nan,AUC=roc_auc_score(yy,pp) if len(set(yy))==2 else np.nan))
    c=pd.DataFrame(cal); P('Blending calibration (pooled OOF, mean over repeats):'); P(c.mean().round(3).to_dict())
    # bootstrap CI of slope on repeat 0
    p=np.zeros(len(yv))
    for idx,pb in oof[('Blending',0)].items(): p[list(idx)]=pb
    rng=np.random.RandomState(0); sl=[];ic=[]
    for _ in range(500):
        i=rng.randint(0,len(yv),len(yv)); pp=np.clip(p[i],1e-4,1-1e-4); l=np.log(pp/(1-pp))
        m=LogisticRegression(C=1e6,max_iter=1000).fit(l.reshape(-1,1),yv[i]); sl.append(m.coef_[0,0]); ic.append(m.intercept_[0])
    P('slope 95% CI',np.percentile(sl,[2.5,97.5]).round(2),'intercept 95% CI',np.percentile(ic,[2.5,97.5]).round(2))
    s=pd.DataFrame(rows).groupby('Subgroup').agg(n=('n','first'),n_pos=('n_pos','first'),n_neg=('n_neg','first'),Acc=('Acc','mean'),Sens=('Sens','mean'),Spec=('Spec','mean'),AUC=('AUC','mean')).round(3)
    P('Blending subgroup performance (pooled OOF, mean over repeats):'); P(s.loc[[k for k in sub]].to_string())
    # CI for subgroup acc via bootstrap rep 0
    ci=[]
    for nm,m in sub.items():
        m=m.values; yy=yv[m]; pr=(p[m]>=.5).astype(int); a=[accuracy_score(yy[j],pr[j]) for j in (rng.randint(0,m.sum(),m.sum()) for _ in range(500))]
        ci.append((nm,np.percentile(a,[2.5,97.5]).round(3).tolist()))
    P('subgroup accuracy 95% bootstrap CI:',ci)
