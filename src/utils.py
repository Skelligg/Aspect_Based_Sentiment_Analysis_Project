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

def is_negated(token):
    # True if this token or its modifiers include negation
    if any(child.dep_ == "neg" for child in token.children):
        return True
    # Sometimes "no" modifies a noun directly ("no issues")
    if token.dep_ == "amod" and token.head.text.lower() == "no":
        return True
    # Handle "not" preceding an adjective ("not bad")
    if token.i > 0 and token.doc[token.i - 1].text.lower() in {"not", "no"}:
        return True
    return False

custom_lexicon = {
    "laggy": -2.5,
    "responsive": 2.0,
    "overheats": -2.0,
    "glare": -1.8,
    "ergonomic": 1.5,
    "heavy": -1.5,
    "drain": -1.8,
    "slow": -2.0,
    "freezes": -2.5,
    "crashes": -2.5,
    "quiet": 1.5,
    "lightweight": 1.8,
    "portable": 1.6,
    "durable": 1.5,
    "fragile": -1.5,
    "loud": -1.8,
    "smooth": 1.8,
    "grainy": -1.2,
    "rebooting": -1.5,
    "drivers": -1.8,
    "lag": -2.0,
    "expensive": -2.0
}