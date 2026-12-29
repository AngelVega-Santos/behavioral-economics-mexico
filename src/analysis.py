"""Phase 2: construction and weighted analysis of ENIF 2024.
Author: Angel Vega-Santos. Uses NumPy/SciPy for survey GLM and Taylor variance.
"""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t
from scipy.optimize import minimize
import matplotlib.pyplot as plt

BEHAVIOR = ['conocimiento','presente','planificacion','cuentas_mentales']
CONTROLS = ['mujer','edad10','edad10_sq','edu_secundaria','edu_media','edu_superior',
            'ocupado','insuficiencia','loc_2','loc_3','loc_4'] + [f'reg_{i}' for i in range(2,7)]
KEYS = {'P4_7_1':1,'P4_7_2':1,'P4_7_3':1,'P12_1':1,'P12_2':2,'P12_3':1,'P12_4':3}
def build(root):
    with ZipFile(root/'data/raw/enif_2024_bd_csv.zip') as z:
        raw=pd.read_csv(z.open('TMODULO.csv'),dtype={'LLAVEMOD':'string'},low_memory=False)
    assert raw.LLAVEMOD.is_unique
    assert raw[['FAC_PER','EST_DIS','UPM_DIS']].notna().all().all() and raw.FAC_PER.gt(0).all()
    d=raw[['LLAVEMOD','FAC_PER','EST_DIS','UPM_DIS']].copy()
    informal=raw[[f'P5_1_{i}' for i in range(1,7)]]
    assert informal.isin([1,2]).all().all()
    formal=pd.Series(False,index=raw.index)
    for i in range(1,10):
        own,save=raw[f'P5_4_{i}'],raw[f'P5_6_{i}']
        assert own.isin([1,2]).all() and save[own==1].isin([1,2]).all() and save[own==2].isna().all()
        formal |= own.eq(1)&save.eq(1)
    d['modalidad']=informal.eq(1).any(axis=1).astype(int)+2*formal.astype(int)
    d['ahorro']=d.modalidad.ne(0).astype(int)
    # Orientation: 100 = greatest present orientation; 8/9 non-substantive.
    for key in ['P4_6_3','P4_8_1','P4_8_2']:
        d[key+'_score']=raw[key].map({1:100,2:50,3:0})
    present_items=[x+'_score' for x in ['P4_6_3','P4_8_1','P4_8_2']]
    d['presente']=d[present_items].mean(axis=1,skipna=False)
    # Planning: no outcome components and no separation (which is its own proxy).
    for key in ['P4_1','P4_2_1']:
        d[key+'_score']=raw[key].map({1:100,2:0})
    d['P4_6_4_score']=raw.P4_6_4.map({1:100,2:50,3:0})
    planning_items=['P4_1_score','P4_2_1_score','P4_6_4_score']
    d['planificacion']=d[planning_items].mean(axis=1,skipna=False)
    # 9 = does not know (incorrect); 8 = refusal, missing; true/false/correct options verified.
    for k,answer in KEYS.items():
        valid=raw[k].isin([1,2,9] if k.startswith('P4_7') or k=='P12_1' else [1,2,3,9])
        d[k+'_score']=np.where(valid,raw[k].eq(answer).astype(float)*100,np.nan)
    knowledge_items=[k+'_score' for k in KEYS]
    d['conocimiento']=d[knowledge_items].mean(axis=1,skipna=False)
    d['conocimiento_obj_25']=d[[k+'_score' for k in ['P12_1','P12_2','P12_3','P12_4']]].mean(axis=1,skipna=False)/25
    d['presente_gasto_25']=d['P4_6_3_score']/25
    d['metas_25']=d['P4_6_4_score']/25
    d['presupuesto']=d['P4_1_score']/100
    d['cuentas_mentales']=raw.P4_2_2.map({1:1,2:0})
    d['curso_financiero']=raw.P4_5.map({1:1,2:0})
    d['insuficiencia']=raw.P4_3.map({1:0,2:1})
    d['edad']=raw.EDAD_V.where(raw.EDAD_V.between(18,97))
    d['mujer']=raw.SEXO.map({1:0,2:1})
    edu=raw.NIV.map({0:'basica_primaria',1:'basica_primaria',2:'basica_primaria',3:'secundaria',
          4:'secundaria',5:'secundaria',6:'media',7:'media',8:'superior',9:'superior',10:'superior',11:'superior'})
    d['escolaridad']=edu
    for k in ['secundaria','media','superior']:
        d['edu_'+k]=np.where(edu.notna(),edu.eq(k).astype(int),np.nan)
    # verified occupational position = actual occupied, including unpaid worker
    d['ocupado']=raw.P3_10.isin(range(1,7)).astype(int)
    d['edad10']=(d.edad-40)/10
    d['edad10_sq']=d.edad10**2
    d['localidad']=raw.TLOC
    d['region']=raw.REGION
    for j in (2,3,4): d[f'loc_{j}']=raw.TLOC.eq(j).astype(int)
    for j in range(2,7): d[f'reg_{j}']=raw.REGION.eq(j).astype(int)
    # Income is conditional; not applicable and refusal remain missing; zero explicit only.
    amount=raw.P3_11A.where(raw.P3_11A.between(0,98000))
    d['ingreso_laboral_mensual']=amount*raw.P3_11B.map({1:52/12,2:2,3:1,4:1/12})
    d.loc[amount.eq(0),'ingreso_laboral_mensual']=0
    d['log_ingreso']=np.log1p(d.ingreso_laboral_mensual)
    d['plan_x_insuf']=d.planificacion/25*d.insuficiencia
    # scale for models: each 25 index points
    for c in BEHAVIOR[:3]: d[c+'_25']=d[c]/25
    return d, {'presente':present_items,'planificacion':planning_items,'conocimiento':knowledge_items}

class Design:
    """Ultimate cluster, stratified with-replacement Taylor variance.
    All original PSU pairs retained, zero contributions for domain exclusions.
    Weights are normalized by full sample mean, without changing point estimates / covariance.
    """
    def __init__(self,d):
        self.weights=d.FAC_PER.to_numpy(float)/d.FAC_PER.mean()
        psu=pd.MultiIndex.from_frame(d[['EST_DIS','UPM_DIS']])
        self.psu,self.keys=pd.factorize(psu,sort=True)
        strata=np.array(self.keys.get_level_values(0))
        self.strata,self.stratum_keys=pd.factorize(strata,sort=True)
        self.counts=np.bincount(self.strata)
        assert np.all(self.counts>1)
        self.df=len(self.keys)-len(self.counts)
    def meat(self,contrib):
        contrib=np.atleast_2d(contrib) if np.ndim(contrib)>1 else np.asarray(contrib)[:,None]
        totals=np.zeros((len(self.keys),contrib.shape[1]))
        np.add.at(totals,self.psu,contrib)
        means=np.zeros((len(self.counts),totals.shape[1]))
        np.add.at(means,self.strata,totals)
        means /= self.counts[:,None]
        residual=totals-means[self.strata]
        correction=(self.counts/(self.counts-1))[self.strata]
        return residual.T@(residual*correction[:,None])
    def ratio(self, y, domain):
        v=np.asarray(y,float); mask=np.asarray(domain,bool)&np.isfinite(v)
        w=self.weights*mask; den=w.sum()
        if not den: return (0,np.nan,np.nan,np.nan,np.nan)
        point=(w*np.nan_to_num(v)).sum()/den
        influence=w*(np.nan_to_num(v)-point)/den
        se=np.sqrt(self.meat(influence)[0,0]); q=t.ppf(.975,self.df)
        return (int(mask.sum()),point,se,point-q*se,point+q*se)

def alpha(items,weights):
    a=items.to_numpy(float); ok=np.isfinite(a).all(axis=1)
    a=a[ok]; w=np.asarray(weights)[ok]; w=w/w.sum()
    centered=a-(a*w[:,None]).sum(axis=0)
    cov=centered.T@(centered*w[:,None]); k=a.shape[1]
    return k/(k-1)*(1-np.trace(cov)/cov.sum()),int(ok.sum())

def fit(d,design,columns,mask,name):
    y=d.ahorro.to_numpy(float)
    X=np.column_stack([np.ones(len(d)),d[columns].to_numpy(float)])
    domain=np.asarray(mask,bool)&np.isfinite(X).all(axis=1)
    X=np.nan_to_num(X); w=design.weights*domain
    def loss(b):
        z=X@b; return (w*(np.logaddexp(0,z)-y*z)).sum()
    def grad(b):
        return X.T@(w*(expit(X@b)-y))
    def hess(b):
        p=expit(X@b); return X.T@(X*(w*p*(1-p))[:,None])
    opt=minimize(loss,np.zeros(X.shape[1]),jac=grad,hess=hess,method='trust-exact',options={'gtol':1e-8,'maxiter':200})
    b=opt.x
    assert np.linalg.norm(grad(b),np.inf)<1e-4,(name,opt.message,grad(b))
    p=expit(X@b); H=hess(b); inv=np.linalg.inv(H)
    U=X*(w*(y-p))[:,None]
    beta_influence=U@inv
    cov=design.meat(beta_influence)
    se=np.sqrt(np.diag(cov)); q=t.ppf(.975,design.df)
    assert np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min()>-1e-10
    coef=pd.DataFrame({'modelo':name,'variable':['constante']+columns,'coef':b,'se':se,
                      'OR':np.exp(b),'OR_inf':np.exp(b-q*se),'OR_sup':np.exp(b+q*se),
                      'p':2*t.sf(np.abs(b/se),design.df),'n':int(domain.sum())})
    # Linearization for weighted standardization: empirical covariate distribution plus coefficient uncertainty.
    wn=w/w.sum(); ames=[]
    for c in columns:
        if c not in ['conocimiento_25','presente_25','planificacion_25','cuentas_mentales','insuficiencia']: continue
        if 'plan_x_insuf' in columns and c in ['planificacion_25','insuficiencia']: continue
        j=1+columns.index(c)
        if c.endswith('_25'):
            # Local probability derivative for a 25-point increase, not finite difference.
            deriv=p*(1-p); individual=deriv*b[j]; value=(wn*individual).sum()
            G=(X*(wn*deriv*(1-2*p)*b[j])[:,None]).sum(0); G[j]+=(wn*deriv).sum()
        else:
            x1=X.copy();x0=X.copy();x1[:,j]=1;x0[:,j]=0
            p1,p0=expit(x1@b),expit(x0@b)
            individual=p1-p0; value=(wn*individual).sum()
            G=(x1*(wn*p1*(1-p1))[:,None]-x0*(wn*p0*(1-p0))[:,None]).sum(0)
        stderr=np.sqrt(design.meat(wn*(individual-value)+beta_influence@G)[0,0])
        ames.append({'modelo':name,'variable':c,'pp':100*value,'inf':100*(value-q*stderr),'sup':100*(value+q*stderr)})
    # Weighted McFadden descriptive pseudo R2.
    mean=(w*y).sum()/w.sum(); null=(w*(-y*np.log(mean)-(1-y)*np.log(1-mean))).sum()
    stats={'modelo':name,'n':int(domain.sum()),'peso_poblacional':int(d.FAC_PER[domain].sum()),
           'pseudo_r2':1-loss(b)/null,'df_diseno':design.df,'gradiente_max':float(np.max(np.abs(grad(b))))}
    return coef,pd.DataFrame(ames),stats,(X,w,b,cov,columns,beta_influence)

def interaction_contrast(model,design):
    X,w,b,cov,cols,beta_influence=model; wn=w/w.sum()
    ip=1+cols.index('planificacion_25'); ir=1+cols.index('insuficiencia'); ii=1+cols.index('plan_x_insuf')
    q=t.ppf(.975,design.df)
    rows=[]; influences=[]; vals=[]
    for r in (0,1):
        hi=X.copy();lo=X.copy()
        for a,pl in [(hi,3),(lo,1)]:
            a[:,ip]=pl;a[:,ir]=r;a[:,ii]=pl*r
        p1,p0=expit(hi@b),expit(lo@b)
        value=(wn*(p1-p0)).sum()
        G=(hi*(wn*p1*(1-p1))[:,None]-lo*(wn*p0*(1-p0))[:,None]).sum(0)
        influence=wn*((p1-p0)-value)+beta_influence@G
        se=np.sqrt(design.meat(influence)[0,0])
        rows.append({'insuficiencia':str(r),'pp_75_menos_25':100*value,'inf':100*(value-q*se),'sup':100*(value+q*se)})
        vals.append(value);influences.append(influence)
    value=vals[1]-vals[0]; se=np.sqrt(design.meat(influences[1]-influences[0])[0,0])
    rows.append({'insuficiencia':'diferencia_1_menos_0','pp_75_menos_25':100*value,'inf':100*(value-q*se),'sup':100*(value+q*se)})
    return pd.DataFrame(rows)

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    tables=root/'reports/tables'; tables.mkdir(parents=True,exist_ok=True)
    (root/'data/processed').mkdir(parents=True,exist_ok=True)
    (root/'figures').mkdir(exist_ok=True)
    d,items=build(root); des=Design(d)
    # local/private only; excluded from public project
    d.drop(columns='LLAVEMOD').to_csv(root/'data/processed/base_analitica.csv',index=False)
    alpha_rows=[]
    for k,cols in items.items():
        a,n=alpha(d[cols],d.FAC_PER); alpha_rows.append({'indice':k,'alpha_ponderado':a,'n_completo':n})
    pd.DataFrame(alpha_rows).to_csv(tables/'consistencia_indices.csv',index=False)
    # Summary means and uncertainty; ratios of weighted totals with full PSU roster.
    results=[]
    for col in ['ahorro','conocimiento','presente','planificacion','cuentas_mentales','insuficiencia','curso_financiero']:
        n,mean,se,lo,hi=des.ratio(d[col],np.ones(len(d),bool))
        factor=1 if col in BEHAVIOR[:3] else 100
        results.append({'variable':col,'n':n,'media_o_pct':mean*factor,'se':se*factor,'inf':lo*factor,'sup':hi*factor})
    pd.DataFrame(results).to_csv(tables/'resumen_ponderado.csv',index=False)
    # Bivariate saving rates: predefined categories, not fitted cutoffs.
    groups={'mujer':d.mujer.map({0:'Hombre',1:'Mujer'}),
            'insuficiencia':d.insuficiencia.map({0:'Suficiente',1:'Insuficiente'}),
            'cuentas_mentales':d.cuentas_mentales.map({0:'No separa',1:'Separa'}),
            'escolaridad':d.escolaridad,
            'edad':pd.cut(d.edad,[17,29,44,59,70,97],labels=['18–29','30–44','45–59','60–70','71+'])}
    for col in BEHAVIOR[:3]:
        # explicit equal-width intervals on a 0–100 scale
        groups[col]=pd.cut(d[col],[-1,100/3+1e-8,200/3+1e-8,100.00001],labels=['Bajo (0–33.3)','Medio (>33.3–66.7)','Alto (>66.7–100)'])
    biv=[]
    for name,g in groups.items():
        for value in g.dropna().unique():
            n,mean,se,lo,hi=des.ratio(d.ahorro,g.eq(value))
            biv.append({'dimension':name,'grupo':str(value),'n':n,'pct':mean*100,'inf':lo*100,'sup':hi*100})
    pd.DataFrame(biv).to_csv(tables/'ahorro_por_grupo.csv',index=False)
    # Model comparison uses same complete cases and same dependent variable
    pred=[c+'_25' for c in BEHAVIOR[:3]]+['cuentas_mentales']
    common=d[CONTROLS+pred].notna().all(axis=1)
    specs=[('M1_socioeconomico',CONTROLS,common),('M2_conductual',pred,common),
           ('M3_integrado',CONTROLS+pred,common),('M4_interaccion',CONTROLS+pred+['plan_x_insuf'],common),
           ('S1_18_70',CONTROLS+pred,common&d.edad.between(18,70)),
           ('S2_sin_insuficiencia',[c for c in CONTROLS if c!='insuficiencia']+pred,common),
           ('S3_ingreso_laboral',[c for c in CONTROLS if c!='ocupado']+pred+['log_ingreso'],common&d.ocupado.eq(1)&d.log_ingreso.notna()),
           ('S4_reactivos',[*CONTROLS,'conocimiento_obj_25','presente_gasto_25','metas_25','presupuesto','cuentas_mentales'],common)]
    coefs=[];ames=[];stats=[]
    for name,cols,mask in specs:
        print('Estimando:',name,flush=True); c,a,s,m=fit(d,des,cols,mask,name); coefs.append(c);ames.append(a);stats.append(s)
        if name=='M4_interaccion':
            interaction_contrast(m,des).to_csv(tables/'contraste_interaccion.csv',index=False)
    coef=pd.concat(coefs,ignore_index=True); ame=pd.concat(ames,ignore_index=True)
    coef.to_csv(tables/'modelos_logit.csv',index=False);ame.to_csv(tables/'efectos_marginales.csv',index=False)
    pd.DataFrame(stats).to_csv(tables/'comparacion_modelos.csv',index=False)
    pd.DataFrame({'variable':d.columns,'n_faltante':d.isna().sum().values}).to_csv(tables/'faltantes_base_analitica.csv',index=False)
    a=ame[(ame.modelo=='M3_integrado')&ame.variable.isin(pred)].copy()
    names={'conocimiento_25':'Conocimiento (+25 puntos)','presente_25':'Orientación al presente (+25 puntos)',
           'planificacion_25':'Planificación (+25 puntos)','cuentas_mentales':'Separa dinero (sí vs. no)'}
    a['label']=a.variable.map(names)
    fig,ax=plt.subplots(figsize=(10,4.7))
    ax.errorbar(a.pp,a.label,xerr=[a.pp-a.inf,a.sup-a.pp],fmt='o',color='#176078',capsize=4)
    ax.axvline(0,color='#8292a3',lw=1,ls='--');ax.set_xlabel('Efecto marginal promedio (puntos porcentuales; IC 95%)')
    ax.set_title('Factores conductuales asociados con el ahorro',loc='left',weight='bold')
    ax.grid(axis='x',alpha=.18);ax.spines[['top','right','left']].set_visible(False)
    fig.text(.01,.014,'ENIF 2024 · Modelo Logit ponderado M3 · Asociaciones ajustadas, no efectos causales.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(root/'figures/efectos_marginales_m3.png',dpi=170,bbox_inches='tight');plt.close(fig)
    print(pd.DataFrame(alpha_rows).to_string(index=False))
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print(pd.DataFrame(stats).to_string(index=False))
    print(coef[(coef.modelo=='M3_integrado')&coef.variable.isin(pred+['insuficiencia'])].round(5).to_string(index=False))
    print(ame[(ame.modelo=='M3_integrado')].round(4).to_string(index=False))
    print(pd.read_csv(tables/'contraste_interaccion.csv').to_string(index=False))
