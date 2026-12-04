import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routes import stocks,sentiment
app=FastAPI(title="StockSense API",version="1.0.0",description="Stock data and Kaggle tweet sentiment analytics. Stock and sentiment signals are independent.")
origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS","http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_credentials=True,allow_methods=["*"],allow_headers=["*"])
app.include_router(stocks.router); app.include_router(sentiment.router)
@app.get("/api/health")
def health(): return {"status":"ok"}
