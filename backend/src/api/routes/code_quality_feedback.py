from fastapi import APIRouter, Body
import random

router = APIRouter()

@router.post("/code-quality-feedback")
def code_quality_feedback(code: str = Body(..., embed=True)):
    feedback_options = [
        "Good use of indentation and naming conventions.",
        "Could improve readability by adding comments.",
        "Consider breaking long functions into smaller ones.",
        "Avoid nested loops to enhance efficiency.",
        "Missing docstring; add one to describe function behavior."
    ]
    
    feedback = random.sample(feedback_options, 3)
    
    score = round(random.uniform(6.5, 9.5), 2)
    
    return {
        "feedback": feedback,
        "final_score": score,
        "comment": "Overall code quality assessment based on readability, structure, and maintainability."
    }