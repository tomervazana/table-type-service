# app/schemas.py
from typing import Literal
from pydantic import BaseModel

class PredictionResponse(BaseModel):
    table_type: Literal["balance", "activity", "unknown"]
    confidence: float
