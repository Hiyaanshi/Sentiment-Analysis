from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from backend.services import sentiment
router=APIRouter(prefix="/api/sentiment",tags=["sentiment"])
class PredictionRequest(BaseModel): text:str=Field(min_length=1,max_length=5000)
@router.post("/predict")
def predict(req:PredictionRequest):
    try: return sentiment.predict(req.text)
    except ValueError as e: raise HTTPException(422,str(e))
    except Exception as e: raise HTTPException(503,str(e))
@router.get("/company/{symbol}")
def company(symbol:str): return sentiment.company_sentiment(symbol)
@router.get("/overview")
def overview(): return sentiment.overview()
@router.get("/model-performance")
def model_performance(): return sentiment.performance()
