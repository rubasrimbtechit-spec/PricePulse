from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
R=Path(__file__).resolve().parents[1]; (R/'data').mkdir(exist_ok=True); (R/'models').mkdir(exist_ok=True)
g=np.random.default_rng(7); n=7000; base=g.uniform(8,180,n); comp=base*g.uniform(.8,1.2,n); inv=g.integers(1,600,n); promo=g.binomial(1,.2,n); hour=g.integers(0,24,n); season=g.integers(1,5,n)
demand=(45+18*promo+season*4-0.22*base+0.08*comp+0.015*inv+8*np.sin(hour/24*6.28)+g.normal(0,7,n)).clip(0,300)
df=pd.DataFrame(dict(base_price=base,competitor_price=comp,inventory=inv,promotion=promo,hour=hour,season=season,demand=demand)); df.to_csv(R/'data/pricing.csv',index=False)
f=list(df.columns[:-1]); a,b,c,d=train_test_split(df[f],df.demand,test_size=.2,random_state=42); m=RandomForestRegressor(n_estimators=150,max_depth=12,n_jobs=4,random_state=42).fit(a,c); joblib.dump(m,R/'models/demand.joblib'); print('Holdout MAE:',round(mean_absolute_error(d,m.predict(b)),2))
