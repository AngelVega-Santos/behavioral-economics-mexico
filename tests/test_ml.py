import unittest
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from machine_learning import BASE,BEH,SEED
class TestML(unittest.TestCase):
    def test_group_isolation(self):
        d=pd.read_csv(ROOT/'data/processed/base_analitica.csv').dropna(subset=BASE+BEH+['ahorro'])
        g=pd.factorize(pd.MultiIndex.from_frame(d[['EST_DIS','UPM_DIS']]))[0]
        tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(d,d.ahorro,g))
        self.assertFalse(set(g[tr])&set(g[te]));self.assertEqual(len(tr),10038);self.assertEqual(len(te),2644)
        for t,v in GroupKFold(n_splits=4,shuffle=True,random_state=SEED).split(d.iloc[tr],d.ahorro.iloc[tr],g[tr]):
            self.assertFalse(set(g[tr[t]])&set(g[tr[v]]))
    def test_output_sanity(self):
        t=ROOT/'reports/tables'
        m=pd.read_csv(t/'metricas_ml.csv')
        self.assertEqual(m.seleccionado_cv.sum(),1)
        self.assertEqual(m.loc[m.cv_auc.idxmax(),'modelo'],m[m.seleccionado_cv].modelo.iloc[0])
        self.assertTrue(m.auc_prueba.between(0,1).all())
        p=pd.read_csv(t/'perfiles_financieros.csv')
        self.assertEqual(p.n.sum(),12694);self.assertAlmostEqual(p.proporcion_ponderada.sum(),100)
        self.assertTrue(p.ahorro.between(0,100).all())
if __name__=='__main__':unittest.main()
