import pandas as pd, numpy as np
import os
D=os.environ.get('LIVER_DATA_DIR','data')+'/'
def load1():
    df=pd.read_csv(D+'cirrhosis.csv'); y=(df['Status']=='D').astype(int)
    X=df.drop(columns=['ID','N_Days','Status','Drug'])
    X=pd.get_dummies(X,columns=['Sex','Ascites','Hepatomegaly','Spiders','Edema'],drop_first=False)
    X['Age_Yr']=X['Age']/365.25; X=X.drop(columns=['Age']); return X,y
def load2():
    df=pd.read_csv(D+'ILPD.csv',sep=';'); y=(df['Selector']==1).astype(int)
    X=pd.get_dummies(df.drop(columns=['Selector']),columns=['Gender'],drop_first=False)
    import os
    if os.environ.get('DEDUP'):
        k=~df.duplicated().values; X,y=X[k].reset_index(drop=True),y[k].reset_index(drop=True)
    return X,y
