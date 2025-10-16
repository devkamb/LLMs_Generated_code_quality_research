import re
def strip_code(s:str)->str:
    return re.sub(r"```[\s\S]*?```","",s or "").strip()

def exact_match(a,b)->float:
    return 1.0 if (a or "").strip()==(b or "").strip() else 0.0

def relaxed_match(a,b)->float:
    A, B = strip_code(a), strip_code(b)
    return 1.0 if A==B else 0.0
