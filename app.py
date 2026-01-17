import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from datetime import datetime
import pytz
import plotly.graph_objects as go

# إعدادات واجهة المستخدم
st.set_page_config(page_title="QUANT-CORE ZOZO v14.6", layout="wide")

ASSETS = {
    'NQ=F': 'Nasdaq 100', 'GC=F': 'Gold', 'CL=F': 'Crude Oil', '^GDAXI': 'DAX 40',
    'EURUSD=X': 'EUR/USD', 'GBPUSD=X': 'GBP/USD', 'USDJPY=X': 'USD/JPY',
    'GBPJPY=X': 'GBP/JPY', 'BTC-USD': 'Bitcoin', '^GSPC': 'S&P 500'
}

def get_morocco_time():
    return datetime.now(pytz.timezone('Africa/Casablanca'))

def get_session_info():
    h = get_morocco_time().hour
    if 8 <= h < 14: return "LONDON 🇬🇧", "#00FF00"
    elif 14 <= h < 18: return "NY-LON 🌍", "#FF00FF"
    elif 18 <= h < 22: return "NEW YORK 🇺🇸", "#00FFFF"
    else: return "ASIAN 🌏", "#FFD700"

@st.cache_data(ttl=300)
def get_data(sym):
    return yf.download(sym, period='40d', interval='15m', progress=False)

def compute_engine(df):
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df['ATR'] = pd.concat([df['High']-df['Low'], (df['High']-df['Close'].shift()).abs()], axis=1).max(axis=1).rolling(14).mean()
    delta = df['Close'].diff()
    df['RSI'] = 100 - (100 / (1 + (delta.where(delta > 0, 0).rolling(14).mean() / (-delta.where(delta < 0, 0).rolling(14).mean() + 1e-9))))
    df['MA50'] = df['Close'].rolling(50).mean()
    df['Returns'] = df['Close'].pct_change(1)
    df['Target'] = np.select([(df['Close'].shift(-4)-df['Close'] > df['ATR']*0.4), (df['Close'].shift(-4)-df['Close'] < -df['ATR']*0.4)], [1, 2], default=0)
    return df.dropna()

# واجهة التطبيق
st.title("🏛️ QUANT-CORE ZOZO Dashboard")
sess_txt, sess_clr = get_session_info()
st.markdown(f"#### Session: <span style='color:{sess_clr}'>{sess_txt}</span> | Morocco Time: {get_morocco_time().strftime('%H:%M:%S')}", unsafe_allow_html=True)

results = []
for sym, name in ASSETS.items():
    try:
        df = compute_engine(get_data(sym))
        f = ['RSI', 'Returns']
        X = df[f].values
        m = XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.05)
        m.fit(X[:-4], df['Target'].values[:-4])
        p_idx = m.predict(X[-1:])[0]
        
        price = df['Close'].iloc[-1]
        atr = df['ATR'].iloc[-1]
        sig = "WAIT ⏳"
        if p_idx == 1: sig = "BUY 🚀"
        elif p_idx == 2: sig = "SELL 📉"
        
        results.append({'Asset': name, 'Price': round(price, 4), 'Signal': sig})
    except: continue

st.table(pd.DataFrame(results))
