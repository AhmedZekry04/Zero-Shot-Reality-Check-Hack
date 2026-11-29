import re

PART = re.compile(r"\b(bolt|nut|washer)s?\b", re.I)
PROMPT = "Which operation must happen earlier? Answer A, B, or C for no required order. Instruction: "


def prompts(text, a, b):
    def one(x, y):
        def replace(m):
            k = m[1].lower()
            return ("part A" if k == x else "part B") if k in (x, y) else k
        return PROMPT + PART.sub(replace, text.lower())
    return one(a, b), one(b, a)
