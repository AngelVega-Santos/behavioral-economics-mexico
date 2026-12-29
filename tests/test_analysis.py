"""Checks run without pytest: python -m unittest discover -s tests."""
from pathlib import Path
import sys, unittest
import numpy as np
import pandas as pd
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analysis import build,Design,fit,BEHAVIOR,CONTROLS
class TestAnalysis(unittest.TestCase):
    def test_taylor_ratio_hand(self):
        d=pd.DataFrame({'FAC_PER':[1,1,1,1], 'EST_DIS':[1,1,2,2], 'UPM_DIS':[1,2,3,4]})
        n,p,se,_,_=Design(d).ratio([0,1,0,1],[True]*4)
        self.assertEqual(n,4); self.assertAlmostEqual(p,.5)
        # Two strata with two PSUs each; each contributes 2/64*2=0.0625.
        self.assertAlmostEqual(se,np.sqrt(.125))
    def test_zero_domain_psu_retained(self):
        d=pd.DataFrame({'FAC_PER':[1,1,1,1], 'EST_DIS':[1,1,2,2], 'UPM_DIS':[1,2,3,4]})
        des=Design(d); n,p,se,_,_=des.ratio([0,1,0,1],[True,True,True,False])
        self.assertEqual(n,3); self.assertAlmostEqual(p,1/3)
        self.assertEqual(des.df,2); self.assertGreater(se,0)
    def test_real_data_and_independent_irls(self):
        d,_=build(ROOT)
        self.assertEqual(len(d),13502); self.assertEqual(d.edad.isna().sum(),10)
        self.assertAlmostEqual(np.average(d.ahorro,weights=d.FAC_PER),.64207957,places=5)
        cols=CONTROLS+[c+'_25' for c in BEHAVIOR[:3]]+['cuentas_mentales']
        mask=d[cols].notna().all(axis=1); self.assertEqual(mask.sum(),12682)
        coef,_,_,_=fit(d,Design(d),cols,mask,'test')
        X=np.column_stack([np.ones(mask.sum()),d.loc[mask,cols]])
        y=d.loc[mask,'ahorro'].to_numpy();w=d.loc[mask,'FAC_PER'].to_numpy(float)
        # Independent Fisher scoring, not the trust-region optimizer.
        b=np.zeros(X.shape[1])
        for _ in range(50):
            p=expit(X@b); step=np.linalg.solve(X.T@(X*(w*p*(1-p))[:,None]),X.T@(w*(y-p)))
            b+=step
            if np.max(np.abs(step))<1e-10:break
        np.testing.assert_allclose(coef.coef,b,atol=1e-7,rtol=1e-7)
        d2=d.copy();d2.FAC_PER*=7
        c2,_,_,_=fit(d2,Design(d2),cols,mask,'rescaled')
        np.testing.assert_allclose(coef.se,c2.se,atol=1e-7,rtol=1e-7)
if __name__=='__main__': unittest.main()
