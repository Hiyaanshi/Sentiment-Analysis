from fastapi import APIRouter, HTTPException, Query
from backend.services import stocks
router=APIRouter(prefix="/api/stocks",tags=["stocks"])
@router.get("/search")
def search(q:str=Query(min_length=1,max_length=80)):
    return {"results":stocks.search(q)}
@router.get("/{symbol}/quote")
def get_quote(symbol:str):
    try: return stocks.quote(symbol)
    except ValueError as e: raise HTTPException(400,str(e))
    except Exception as e: raise HTTPException(502,f"Quote unavailable: {e}")
@router.get("/{symbol}/history")
def get_history(symbol:str,period:str="1y"):
    try: return stocks.history(symbol,period)
    except ValueError as e: raise HTTPException(400,str(e))
    except Exception as e: raise HTTPException(502,f"History unavailable: {e}")
@router.get("/{symbol}")
def get_stock(symbol:str):
    try: return stocks.quote(symbol)
    except ValueError as e: raise HTTPException(400,str(e))
    except Exception as e: raise HTTPException(502,f"Stock unavailable: {e}")
