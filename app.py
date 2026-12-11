from pathlib import Path
import streamlit as st,pandas as pd,joblib,subprocess,sys,numpy as np
R=Path(__file__).parent
if not (R/'models/demand.joblib').exists(): subprocess.run([sys.executable,str(R/'src/train.py')],check=True)
m=joblib.load(R/'models/demand.joblib'); st.title('PricePulse — Adaptive Dynamic Pricing')
base=st.number_input('Base price',1.,1000.,50.); comp=st.number_input('Competitor price',1.,1000.,48.); inv=st.number_input('Inventory',1,10000,120); promo=st.checkbox('Promotion'); hour=st.slider('Hour',0,23,14); season=st.selectbox('Season',[1,2,3,4])
if st.button('Recommend price'):
 prices=np.linspace(base*.65,base*1.4,40); X=pd.DataFrame({'base_price':prices,'competitor_price':comp,'inventory':inv,'promotion':int(promo),'hour':hour,'season':season}); dem=m.predict(X).clip(0,inv); i=int(np.argmax(prices*dem)); st.metric('Recommended price',f'{prices[i]:.2f}'); st.metric('Estimated revenue',f'{prices[i]*dem[i]:.2f}'); st.metric('Estimated demand',f'{dem[i]:.1f}')
st.dataframe(pd.read_csv(R/'data/pricing.csv').head(15))
