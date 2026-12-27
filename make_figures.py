import os; os.makedirs('figs',exist_ok=True)
import pickle,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg')
import os; os.makedirs('figs',exist_ok=True)
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix
from data_loading import *
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
C=['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7','#56B4E9']
# A confusion matrices
fig,ax=plt.subplots(1,2,figsize=(6.4,2.9))
for a,(t,cm) in zip(ax,[('DS1 Cirrhosis (n=84)',[[48,4],[9,23]]),('DS2 ILPD (n=117)',[[15,19],[3,80]])]):
    cm=np.array(cm); a.imshow(cm,cmap='Blues',vmin=0,vmax=cm.max()*1.4)
    for i in range(2):
        for j in range(2): a.text(j,i,cm[i,j],ha='center',va='center',fontsize=14,color='white' if cm[i,j]>cm.max()*.55 else 'black')
    a.set_xticks([0,1]);a.set_yticks([0,1]);a.set_xticklabels(['Pred 0','Pred 1']);a.set_yticklabels(['True 0','True 1']);a.set_title(t,fontsize=9)
    tn,fp,fn,tp=cm.ravel(); a.set_xlabel(f'Sens {tp/(tp+fn):.3f} | Spec {tn/(tn+fp):.3f} | BalAcc {(tp/(tp+fn)+tn/(tn+fp))/2:.3f}',fontsize=8)
    for s in a.spines.values(): s.set_visible(False)
plt.tight_layout(); plt.savefig('figs/fig_confusion_blending.png'); plt.close()
# B calibration + DCA (OOF, repeat 0)
fig,ax=plt.subplots(2,2,figsize=(6.6,5.6))
for c,(key,y,name) in enumerate([('ds1',load1()[1].values,'DS1 Cirrhosis'),('ds2',load2()[1].values,'DS2 ILPD')]):
    df,oof=pickle.load(open(f'results/cv_{key}.pkl','rb')); p=np.zeros(len(y))
    for idx,pb in oof[('Blending',0)].items(): p[list(idx)]=pb
    fp_,mp=calibration_curve(y,p,n_bins=8,strategy='quantile')
    a=ax[0,c]; a.plot([0,1],[0,1],'k--',lw=1,label='Ideal'); a.plot(mp,fp_,'o-',color=C[0],label='Blending (OOF)'); a.set_xlabel('Mean predicted probability'); a.set_ylabel('Observed fraction'); a.set_title(name+' calibration'); a.legend(frameon=False,fontsize=8)
    th=np.linspace(.01,.95,95); n=len(y); prev=y.mean(); nb=[];na=[]
    for t in th:
        pp=p>=t; tp=(pp&(y==1)).sum(); fpp=(pp&(y==0)).sum(); nb.append(tp/n-fpp/n*t/(1-t)); na.append(prev-(1-prev)*t/(1-t))
    a=ax[1,c]; a.plot(th,nb,color=C[0],label='Blending'); a.plot(th,na,color=C[2],ls='--',label='Treat all'); a.axhline(0,color=C[3],ls=':',label='Treat none'); a.set_ylim(-0.1,prev+.05); a.set_xlabel('Threshold probability'); a.set_ylabel('Net benefit'); a.set_title(name+' decision curve'); a.legend(frameon=False,fontsize=8)
plt.tight_layout(); plt.savefig('figs/fig_calibration_dca.png'); plt.close()
# C subgroups
subs={}
for key,loader in [('ds1',load1),('ds2',load2)]:
    X,y=loader(); X=X.reset_index(drop=True); yv=y.values; df,oof=pickle.load(open(f'results/cv_{key}.pkl','rb'))
    if key=='ds1': S={'Female':X.Sex_F==1,'Male':X.Sex_M==1,'Age<med':X.Age_Yr<X.Age_Yr.median(),'Age>=med':X.Age_Yr>=X.Age_Yr.median(),'Bili>=Q3':X.Bilirubin>=X.Bilirubin.quantile(.75),'Bili<Q3':X.Bilirubin<X.Bilirubin.quantile(.75),'Cu>=Q3':X.Copper>=X.Copper.quantile(.75),'Cu<Q3':X.Copper<X.Copper.quantile(.75)}
    else: S={'Female':X.Gender_Female==1,'Male':X.Gender_Male==1,'Age<med':X.Age<X.Age.median(),'Age>=med':X.Age>=X.Age.median(),'TB>=Q3':X.TB>=X.TB.quantile(.75),'TB<Q3':X.TB<X.TB.quantile(.75)}
    rows=[]
    for rep in sorted(df.rep.unique()):
        p=np.zeros(len(yv))
        for idx,pb in oof[('Blending',rep)].items(): p[list(idx)]=pb
        for k,m in S.items():
            m=m.values; yy=yv[m]; pr=(p[m]>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(yy,pr,labels=[0,1]).ravel()
            rows.append(dict(k=k,n=m.sum(),npos=yy.sum(),acc=(tn+tp)/len(yy),sens=tp/(tp+fn),spec=tn/(tn+fp) if tn+fp else np.nan))
    subs[key]=pd.DataFrame(rows).groupby('k',sort=False).mean()
    subs[key].to_csv(f'results/sub_{key}.csv')
fig,ax=plt.subplots(1,2,figsize=(7.4,3.4),gridspec_kw={'width_ratios':[8,6]})
for a,key,t in zip(ax,['ds1','ds2'],['DS1 Cirrhosis','DS2 ILPD']):
    d=subs[key]; x=np.arange(len(d)); w=.26
    for i,(c,l) in enumerate([('acc','Accuracy'),('sens','Sensitivity'),('spec','Specificity')]): a.bar(x+(i-1)*w,d[c],w,color=C[i],label=l)
    a.set_xticks(x); a.set_xticklabels([f'{k}\nn={int(r.n)}\n({int(r.npos)}+)' for k,r in d.iterrows()],fontsize=6); a.set_ylim(0,1.05); a.set_title(t); 
ax[0].legend(frameon=False,fontsize=7,ncol=3,loc='upper center',bbox_to_anchor=(0.5,-0.22))
plt.tight_layout(); plt.savefig('figs/fig_subgroups.png'); plt.close()
# D ladder
d=pd.concat([pd.read_csv('results/leak_results.csv'),pd.read_csv('results/leak2_results.csv')]); d['s']=d.scen.str[:2]
labs=['Clean','+Prep\nleak','+Global\nSMOTE','+Global\nrandom OS','Split after\nrandom OS']; ss=['S0','S1','S2','S3','S4']
fig,ax=plt.subplots(2,2,figsize=(7.2,5.6),sharey='row')
for r,ds in enumerate(['ds1','ds2']):
    for c,reg in enumerate(['unreg','tuned']):
        a=ax[r,c]
        for i,m in enumerate(['KNN','SVC','MLP','RF','Voting','Blending']):
            v=d[(d.ds==ds)&(d.reg==reg)&(d.Model==m)].groupby('s').BalAcc.mean().loc[ss]
            a.plot(range(5),v.values,'o-',color=C[i],lw=2.2 if m=='Blending' else 1.2,ms=3,label=m)
        a.set_xticks(range(5)); a.set_xticklabels(labs,fontsize=6.5); a.set_title(f"{'DS1 Cirrhosis' if ds=='ds1' else 'DS2 ILPD'} - {'unregularized' if reg=='unreg' else 'tuned'}",fontsize=9)
        if c==0:a.set_ylabel('Balanced accuracy')
ax[0,0].legend(frameon=False,fontsize=7,ncol=2)
plt.tight_layout(); plt.savefig('figs/fig_leak_ladder.png'); plt.close()
print(subs['ds1'].round(3)); print(subs['ds2'].round(3))
