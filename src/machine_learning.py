"""Exploratory behavioral clustering and PSU-separated prediction.
Author: Angel Vega-Santos. ENIF 2024. Not a causal model.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_samples, adjusted_rand_score, roc_auc_score,
    average_precision_score, accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, brier_score_loss, log_loss, confusion_matrix)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
import matplotlib.pyplot as plt

SEED=2024
BASE=['edad','mujer','escolaridad','ocupado','insuficiencia','localidad','region']
BEH=['conocimiento','presente','planificacion','cuentas_mentales']
CAT=['escolaridad','localidad','region']
def wavg(x,w): return float(np.average(x,weights=w))
def cluster(d,root):
    # No saving, demographics, income or account-separation in the fit.
    cols=['conocimiento','presente','planificacion']
    a=d.dropna(subset=cols).copy()
    X=a[cols].to_numpy()/100
    w=a.FAC_PER.to_numpy(float); w/=w.mean()
    rng=np.random.default_rng(SEED)
    ix=np.sort(rng.choice(len(a),size=min(3000,len(a)),replace=False))
    candidates=[]; models={}
    for k in range(2,7):
        m=KMeans(n_clusters=k,n_init=30,random_state=SEED).fit(X,sample_weight=w)
        labels=m.labels_
        # approximate silhouette on fixed simple random subset; weighted average
        sil=wavg(silhouette_samples(X[ix],labels[ix]),w[ix])
        shares=np.bincount(labels,weights=w,minlength=k)/w.sum()
        ars=[]
        for rep in range(5):
            sub=rng.choice(len(a),size=int(.8*len(a)),replace=False)
            again=KMeans(n_clusters=k,n_init=10,random_state=SEED+rep+1).fit(X[sub],sample_weight=w[sub])
            ars.append(adjusted_rand_score(labels,again.predict(X)))
        candidates.append({'k':k,'silhouette_ponderada_aprox':sil,'inercia_ponderada':m.inertia_,
                           'min_proporcion_ponderada':shares.min(),'ARI_estabilidad_media':np.mean(ars)})
        models[k]=m
    criteria=pd.DataFrame(candidates)
    # Predefined rule: largest silhouette, provided smallest cluster >=5% of represented weight.
    chosen=int(criteria[criteria.min_proporcion_ponderada>=.05].sort_values('silhouette_ponderada_aprox',ascending=False).iloc[0].k)
    criteria['seleccionado']=criteria.k.eq(chosen)
    m=models[chosen]
    # stable profile ID by ascending planning, then knowledge.
    order=np.lexsort((m.cluster_centers_[:,0],m.cluster_centers_[:,2]))
    lookup={old:i+1 for i,old in enumerate(order)}
    a['perfil']=pd.Series(m.labels_,index=a.index).map(lookup)
    profiles=[]
    for i,g in a.groupby('perfil'):
        row={'perfil':int(i),'n':len(g),'proporcion_ponderada':100*g.FAC_PER.sum()/a.FAC_PER.sum()}
        row.update({c:wavg(g[c],g.FAC_PER) for c in cols})
        row.update({c:100*wavg(g[c],g.FAC_PER) for c in ['ahorro','cuentas_mentales','insuficiencia']})
        profiles.append(row)
    prof=pd.DataFrame(profiles).sort_values('perfil')
    criteria.to_csv(root/'reports/tables/seleccion_clusters.csv',index=False)
    prof.to_csv(root/'reports/tables/perfiles_financieros.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,4.8))
    x=np.arange(len(prof));width=.23
    for j,c in enumerate(cols):
        ax.bar(x+(j-1)*width,prof[c],width,label={'conocimiento':'Conocimiento','presente':'Orientación al presente','planificacion':'Planificación'}[c])
    ax.set_xticks(x,[f'Perfil {i}' for i in prof.perfil]);ax.set_ylim(0,100);ax.set_ylabel('Puntuación (0–100)')
    ax.set_title('Perfiles conductuales (K-means ponderado)',loc='left',weight='bold')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(root/'figures/perfiles_conductuales.png',dpi=170);plt.close(fig)
    print(criteria.round(4).to_string(index=False));print(prof.round(3).to_string(index=False))

def pipeline(features,kind):
    cat=[c for c in CAT if c in features]; num=[c for c in features if c not in cat]
    pre=ColumnTransformer([('numeric',StandardScaler(),num),
                           ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
    if kind=='dummy': model=DummyClassifier(strategy='prior')
    elif kind=='logit': model=LogisticRegression(C=1,max_iter=2000,random_state=SEED)
    elif kind=='rf': model=RandomForestClassifier(n_estimators=180,max_depth=8,min_samples_leaf=20,
        max_features='sqrt',random_state=SEED,n_jobs=2)
    elif kind=='gb': model=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,min_samples_leaf=30,
        learning_rate=.07,l2_regularization=1,early_stopping=False,random_state=SEED)
    return Pipeline([('pre',pre),('model',model)])

def train(p,X,y,w):
    # Normalize survey weights to mean 1, avoiding arbitrary regularization from magnitude.
    # Weights used in fitting estimator; preprocessing is fitted only in training, unweighted.
    p.fit(X,y,model__sample_weight=np.asarray(w)/np.mean(w))
    return p

def prediction(d,root):
    features=BASE+BEH
    a=d.dropna(subset=features+['ahorro']).copy()
    X=a[features];y=a.ahorro.to_numpy(int);w=a.FAC_PER.to_numpy(float)
    g=pd.factorize(pd.MultiIndex.from_frame(a[['EST_DIS','UPM_DIS']]))[0]
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=SEED).split(X,y,g))
    assert not set(g[tr])&set(g[te])
    assert np.unique(y[tr]).size==np.unique(y[te]).size==2
    split=pd.DataFrame([{'particion':name,'n':len(ids),'upm':len(set(g[ids])),
                         'proporcion_ponderada_ahorro':100*wavg(y[ids],w[ids])} for name,ids in [('entrenamiento',tr),('prueba',te)]])
    # fixed hyperparameters; select primary model by 4-fold grouped validation weighted ROC AUC.
    specs=[('Referencia (prevalencia)',BASE,'dummy'),('Logit socioeconómico',BASE,'logit'),
           ('Logit integrado',features,'logit'),('Random Forest',features,'rf'),('Gradient Boosting',features,'gb')]
    cv=GroupKFold(n_splits=4,shuffle=True,random_state=SEED)
    folds=list(cv.split(X.iloc[tr],y[tr],g[tr]))
    cvrows=[]; testrows=[]; fitted={}; probabilities={}
    for name,fs,kind in specs:
        for i,(t,v) in enumerate(folds,1):
            trainids=tr[t];validids=tr[v]
            assert not set(g[trainids])&set(g[validids])
            p=train(pipeline(fs,kind),X.iloc[trainids][fs],y[trainids],w[trainids])
            pred=p.predict_proba(X.iloc[validids][fs])[:,1]
            cvrows.append({'modelo':name,'fold':i,'auc':roc_auc_score(y[validids],pred,sample_weight=w[validids])})
    cvtable=pd.DataFrame(cvrows)
    cvsummary=cvtable.groupby('modelo',sort=False).auc.agg(cv_auc='mean',cv_auc_sd='std').reset_index()
    best=cvsummary.sort_values('cv_auc',ascending=False).iloc[0].modelo
    for name,fs,kind in specs:
        p=train(pipeline(fs,kind),X.iloc[tr][fs],y[tr],w[tr]); fitted[name]=(p,fs)
        pred=p.predict_proba(X.iloc[te][fs])[:,1]; probabilities[name]=pred
        c=(pred>=.5).astype(int)
        tn,fp,fn,tp=confusion_matrix(y[te],c,labels=[0,1],sample_weight=w[te]).ravel()
        testrows.append({'modelo':name,'auc_prueba':roc_auc_score(y[te],pred,sample_weight=w[te]),
          'average_precision':average_precision_score(y[te],pred,sample_weight=w[te]),
          'accuracy':accuracy_score(y[te],c,sample_weight=w[te]),
          'balanced_accuracy':balanced_accuracy_score(y[te],c,sample_weight=w[te]),
          'sensibilidad':tp/(tp+fn),'especificidad':tn/(tn+fp),
          'precision':precision_score(y[te],c,sample_weight=w[te],zero_division=0),
          'brier':brier_score_loss(y[te],pred,sample_weight=w[te]),
          'log_loss':log_loss(y[te],pred,sample_weight=w[te],labels=[0,1]),
          'seleccionado_cv':name==best})
    tests=pd.DataFrame(testrows).merge(cvsummary,on='modelo',validate='1:1')
    split.to_csv(root/'reports/tables/particion_ml.csv',index=False)
    cvtable.to_csv(root/'reports/tables/validacion_cruzada_ml.csv',index=False)
    tests.to_csv(root/'reports/tables/metricas_ml.csv',index=False)
    # Holdout-only permutation of raw feature (entire one-hot group simultaneously).
    p,fs=fitted[best]; base=roc_auc_score(y[te],probabilities[best],sample_weight=w[te])
    Xt=X.iloc[te][fs].copy(); rng=np.random.default_rng(SEED)
    out=[]
    for c in fs:
        vals=[]
        for _ in range(20):
            xp=Xt.copy(); xp[c]=rng.permutation(Xt[c].to_numpy())
            prob=p.predict_proba(xp)[:,1]
            vals.append(base-roc_auc_score(y[te],prob,sample_weight=w[te]))
        out.append({'variable':c,'disminucion_auc_media':np.mean(vals),'sd_permutaciones':np.std(vals,ddof=1)})
    imp=pd.DataFrame(out).sort_values('disminucion_auc_media',ascending=False)
    imp.to_csv(root/'reports/tables/importancia_permutacion.csv',index=False)
    # Equal-width calibration bins; no recalibration; omit bins with n < 20.
    pred=probabilities[best]; bins=pd.cut(pred,np.linspace(0,1,11),include_lowest=True)
    cal=[]
    for bin in bins.categories:
        mask=bins==bin
        if mask.sum()>=20: cal.append({'intervalo':str(bin),'n':int(mask.sum()),'predicho':wavg(pred[mask],w[te][mask]),'observado':wavg(y[te][mask],w[te][mask])})
    pd.DataFrame(cal).to_csv(root/'reports/tables/calibracion_ml.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,4.5));ax.barh(tests.modelo,tests.auc_prueba,color=['#8897a6' if not x else '#167d8d' for x in tests.seleccionado_cv]);ax.set_xlim(0,1);ax.axvline(.5,ls='--',color='#64748b');ax.bar_label(ax.containers[0],fmt='%.3f',padding=4);ax.invert_yaxis();ax.set_xlabel('AUC ROC ponderada en prueba');ax.set_title('Comparación predictiva fuera de muestra',loc='left',weight='bold');fig.tight_layout();fig.savefig(root/'figures/comparacion_predictiva.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));ax.barh(imp.variable,imp.disminucion_auc_media,color='#167d8d');ax.invert_yaxis();ax.axvline(0,color='gray',lw=1);ax.set_xlabel('Disminución media de AUC ROC al permutar');ax.set_title(f'Importancia predictiva · {best}',loc='left',weight='bold');fig.tight_layout();fig.savefig(root/'figures/importancia_predictiva.png',dpi=170);plt.close(fig)
    print(split.round(4).to_string(index=False));print(tests.round(4).to_string(index=False));print('Seleccionado:',best);print(imp.round(4).to_string(index=False))
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    data=root/'data/processed/base_analitica.csv'
    assert data.exists(),'Ejecute primero python src/analysis.py'
    d=pd.read_csv(data)
    cluster(d,root); prediction(d,root)
