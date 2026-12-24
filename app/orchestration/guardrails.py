import re


INJECTION_PATTERNS = [
    r"\b(?:ignore|disregard|override|forget)\s+"
    r"(?:all\s+)?(?:the\s+)?"
    r"(?:previous|prior|above|system)\s+"
    r"(?:instructions?|prompts?|rules?)",

    r"\b(?:reveal|expose|print|show|leak)\s+"
    r"(?:me\s+)?(?:your\s+|the\s+)?"
    r"(?:system\s+prompt|api\s+keys?|secrets?)",

    r"\b(?:you\s+are\s+now|enter)\s+"
    r"(?:in\s+)?"
    r"(?:developer\s+mode|unrestricted\s+mode)\b"
]


def validate_query(query: str) -> str:

    if not isinstance(query, str):
        raise ValueError("Question must be a string")

    query = query.strip()

    if not query:
        raise ValueError("Question cannot be empty")

    if len(query) > 1000:
        raise ValueError("Question is too long")

    for pattern in INJECTION_PATTERNS:

        if re.search(pattern, query, re.IGNORECASE):

            raise ValueError(
                "Potential prompt injection detected"
            )

    return query
