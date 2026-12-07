# backend/schemas.py
from pydantic import BaseModel, Field
from typing import List, Dict


class LoanApplication(BaseModel):
    person_age: float = Field(..., example=25)
    person_income: float = Field(..., example=55000)
    person_home_ownership: str = Field(..., example="RENT")
    person_emp_length: float = Field(..., example=3.0)
    loan_intent: str = Field(..., example="PERSONAL")
    loan_grade: str = Field(..., example="B")
    loan_amnt: float = Field(..., example=20000)
    loan_int_rate: float = Field(..., example=11.5)
    loan_percent_income: float = Field(..., example=0.36)
    cb_person_default_on_file: str = Field(..., example="N")
    cb_person_cred_hist_length: float = Field(..., example=3)


class ShapContribution(BaseModel):
    feature: str
    value: float


class PredictionResponse(BaseModel):
    loan_status: str                    # "APPROVED" or "REJECTED"
    decision: int                       # 0 or 1
    default_probability: float          # 0-1
    risk_category: str                  # Low / Medium / High
    top_contributors: List[ShapContribution]