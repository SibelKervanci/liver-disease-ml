"""Main run: reproduces the holdout tables/figures (Tables 2-3) with the fixed hyperparameters in pipeline_lib.P.
Usage: python run_main_pipeline.py   (data in ./data/cirrhosis.csv and ./data/ILPD.csv; outputs in ./results)"""
import os; os.makedirs("results",exist_ok=True)
from pipeline_lib import *
from data_loading import load1, load2
# ═════════════════════════════════════════════════════════════════════════════
# DS1 — CIRRHOSIS (Prognoz)
# ═════════════════════════════════════════════════════════════════════════════
X1,y1 = load1()

r1,c1,s1 = run(X1,y1,'ds1',ClinicalCirrhosis(),"ds1",
    "Cirrhosis Patient Survival (Mayo Clinic)",
    {0:"Survived/Transplant",1:"Death"},
    {'sex':{'map':{'Sex_F':'Female','Sex_M':'Male'}},
     'age':{'col':'Age_Yr'},
     'bili':{'col':'Bilirubin','q':0.75},
     'copper':{'col':'Copper','q':0.75}})

# ═════════════════════════════════════════════════════════════════════════════
# DS2 — ILPD (Indian Liver Patient Dataset, Teshis)
#   UCI orijinal dosya: 583 satir, BASLIKSIZ -> header=None ile yuklenir
#   Selector: 1=hasta, 2=saglikli -> 1=disease(1), 2=healthy(0)
#   A/G_Ratio'da 4 eksik deger var -> pipeline imputer doldurur
# ═════════════════════════════════════════════════════════════════════════════
X2,y2 = load2()

r2,c2,s2 = run(X2,y2,'ds2',ClinicalDiagnosis(),"ds2",
    "Liver Disease Diagnosis (ILPD)",
    {0:"No Disease",1:"Disease"},
    {'sex':{'map':{'Gender_Male':'Male','Gender_Female':'Female'}},
     'age':{'col':'Age'},
     'tb':{'col':'TB','q':0.75}})

# ═════════════════════════════════════════════════════════════════════════════
# CROSS-DATASET COMPARISON
# ═════════════════════════════════════════════════════════════════════════════
log("\n" + "="*60 + "\nCROSS-DATASET COMPARISON\n" + "="*60)
comp=[]
for nm in r1.index:
    if nm in r2.index:
        comp.append({'Model':nm,
                     'DS1_Acc':r1.loc[nm,'Accuracy'],'DS1_F1':r1.loc[nm,'F1'],
                     'DS1_AUC':r1.loc[nm,'ROC-AUC'],
                     'DS2_Acc':r2.loc[nm,'Accuracy'],'DS2_F1':r2.loc[nm,'F1'],
                     'DS2_AUC':r2.loc[nm,'ROC-AUC']})
comp_df=pd.DataFrame(comp).set_index('Model')
log(comp_df.to_string())
comp_df.to_csv(OUT/"comparison.csv")

fig,axes=plt.subplots(1,3,figsize=(18,6))
fig.suptitle("Cross-Dataset Comparison",fontweight='bold')
x=np.arange(len(comp_df)); w=0.35
for ax,(m1,m2,lbl) in zip(axes,[('DS1_Acc','DS2_Acc','Accuracy'),
                                  ('DS1_F1','DS2_F1','F1'),
                                  ('DS1_AUC','DS2_AUC','ROC-AUC')]):
    ax.bar(x-w/2,comp_df[m1],w,label='Cirrhosis',color='#1565C0',edgecolor='black')
    ax.bar(x+w/2,comp_df[m2],w,label='ILPD',color='#C62828',edgecolor='black')
    ax.set_xticks(x); ax.set_xticklabels(comp_df.index,rotation=45,ha='right',fontsize=9)
    ax.set_title(lbl,fontweight='bold'); ax.set_ylim(0,1.1); ax.legend(fontsize=9)
plt.tight_layout(); savefig(fig,"cross_comparison","combined")

log(f"\nTAMAMLANDI -> {OUT.resolve()}")
flush_log()
