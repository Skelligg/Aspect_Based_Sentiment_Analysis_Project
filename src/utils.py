import re

# used in implementation 1 for expanding contractions
def expand_contractions(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'")

    text = re.sub(r"(?i)\bdidn't\b", "did not", text)
    text = re.sub(r"(?i)\bdoesn't\b", "does not", text)
    text = re.sub(r"(?i)\bcan't\b", "can not", text)
    text = re.sub(r"(?i)\bwon't\b", "will not", text)
    text = re.sub(r"(?i)\bn't\b", " not", text)
    return text