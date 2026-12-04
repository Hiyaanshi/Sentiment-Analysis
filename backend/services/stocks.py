from __future__ import annotations
import re

POPULAR = [
 {"symbol":"RELIANCE.NS","name":"Reliance Industries","exchange":"NSE"},
 {"symbol":"TCS.NS","name":"Tata Consultancy Services","exchange":"NSE"},
 {"symbol":"INFY.NS","name":"Infosys","exchange":"NSE"},
 {"symbol":"HDFCBANK.NS","name":"HDFC Bank","exchange":"NSE"},
 {"symbol":"AAPL","name":"Apple Inc.","exchange":"NASDAQ"},
 {"symbol":"MSFT","name":"Microsoft Corporation","exchange":"NASDAQ"},
 {"symbol":"GOOGL","name":"Alphabet Inc.","exchange":"NASDAQ"},
 {"symbol":"WIPRO.NS","name":"Wipro Limited","exchange":"NSE"},
 {"symbol":"ICICIBANK.NS","name":"ICICI Bank","exchange":"NSE"},
 {"symbol":"SBIN.NS","name":"State Bank of India","exchange":"NSE"},
 {"symbol":"AXISBANK.NS","name":"Axis Bank","exchange":"NSE"},
 {"symbol":"ITC.NS","name":"ITC Limited","exchange":"NSE"},
 {"symbol":"BHARTIARTL.NS","name":"Bharti Airtel","exchange":"NSE"},
 {"symbol":"HINDUNILVR.NS","name":"Hindustan Unilever","exchange":"NSE"},
 {"symbol":"AMZN","name":"Amazon.com Inc.","exchange":"NASDAQ"},
 {"symbol":"NVDA","name":"NVIDIA Corporation","exchange":"NASDAQ"},
 {"symbol":"TSLA","name":"Tesla Inc.","exchange":"NASDAQ"},
]
ALIASES = {"RELIANCE":"RELIANCE.NS","RELIANCE INDUSTRIES":"RELIANCE.NS","TCS":"TCS.NS","TATA CONSULTANCY SERVICES":"TCS.NS","INFY":"INFY.NS","INFOSYS":"INFY.NS","HDFC BANK":"HDFCBANK.NS","HDFC BANK LIMITED":"HDFCBANK.NS","HDFCBANK":"HDFCBANK.NS","ICICI BANK":"ICICIBANK.NS","ICICI BANK LIMITED":"ICICIBANK.NS","WIPRO":"WIPRO.NS","WIPRO LIMITED":"WIPRO.NS","STATE BANK OF INDIA":"SBIN.NS","SBI":"SBIN.NS","AXIS BANK":"AXISBANK.NS","ITC":"ITC.NS","BHARTI AIRTEL":"BHARTIARTL.NS","HINDUSTAN UNILEVER":"HINDUNILVR.NS","APPLE":"AAPL","APPLE INC":"AAPL","MICROSOFT":"MSFT","MICROSOFT CORPORATION":"MSFT","ALPHABET":"GOOGL","GOOGLE":"GOOGL","AMAZON":"AMZN","NVIDIA":"NVDA","TESLA":"TSLA"}
def norm_symbol(value: str) -> str:
    s=value.strip().upper()
    if s in ALIASES: return ALIASES[s]
    if not re.fullmatch(r"[A-Z0-9.^$=-]{1,24}",s): raise ValueError("Invalid stock symbol")
    return s
def search(q: str):
    q=q.strip().upper()
    if not q: return []
    out=[x.copy() for x in POPULAR if q in x["symbol"].upper() or q in x["name"].upper()]
    mapped=ALIASES.get(q)
    if mapped and not any(x["symbol"]==mapped for x in out):
        out.insert(0,next(({**x} for x in POPULAR if x["symbol"]==mapped),{"symbol":mapped,"name":q.title(),"exchange":"Yahoo Finance"}))
    if re.fullmatch(r"[A-Z0-9.^$=-]{1,24}",q) and not any(x["symbol"]==q for x in out):
        symbol=ALIASES.get(q,q)
        if not any(x["symbol"]==symbol for x in out): out.insert(0,{"symbol":symbol,"name":symbol,"exchange":"Yahoo Finance"})
    return out[:10]
def _ticker(symbol):
    try:
        import yfinance as yf
    except ImportError as e: raise RuntimeError("Stock data is unavailable because yfinance is not installed. Install requirements.txt.") from e
    return yf.Ticker(norm_symbol(symbol))
def quote(symbol):
    ticker=_ticker(symbol)
    info=ticker.get_info()
    hist=ticker.history(period="5d", auto_adjust=False)
    if hist.empty: return {"symbol":norm_symbol(symbol),"available":False,"message":"Yahoo Finance returned no quote data."}
    row=hist.iloc[-1]; prev=hist.iloc[-2] if len(hist)>1 else None
    price=float(row.Close) if row.Close is not None else None
    previous=float(prev.Close) if prev is not None and prev.Close else None
    return {"symbol":norm_symbol(symbol),"name":info.get("longName") or info.get("shortName") or norm_symbol(symbol),
      "exchange":info.get("exchange") or info.get("fullExchangeName") or "—","currency":info.get("currency"),
      "price":price,"previous_close":previous,"change":price-previous if price is not None and previous is not None else None,
      "change_percent":((price/previous)-1)*100 if price is not None and previous else None,
      "updated_at":hist.index[-1].isoformat(),"data_type":"latest available historical close","delayed":None,
      "available":True,"volume":int(row.Volume) if row.Volume is not None else None}
def history(symbol, period="1y"):
    periods={"1d":"1d","1w":"5d","1m":"1mo","6m":"6mo","1y":"1y","5y":"5y","1d_intraday":"1d"}
    p=period.lower()
    if p not in periods: raise ValueError("period must be one of 1d, 1w, 1m, 6m, 1y, 5y")
    frame=_ticker(symbol).history(period=periods[p],interval="5m" if p=="1d" else "1d",auto_adjust=False)
    return {"symbol":norm_symbol(symbol),"period":p,"available":not frame.empty,
      "data":[{"date":idx.isoformat(),"price":float(row.Close),"volume":int(row.Volume) if row.Volume is not None else None} for idx,row in frame.iterrows() if row.Close is not None],
      "message":None if not frame.empty else "No historical data returned by Yahoo Finance."}
