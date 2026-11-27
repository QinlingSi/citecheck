def clean_text(s):
    if not s: 
        return ""
    return " ".join(s.split())