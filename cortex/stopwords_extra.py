"""Domain-specific noise term sets for optional query cleanup."""

GREETING_WORDS = frozenset({"hi", "hello", "hey", "please", "thanks", "thank"})
FILLER_WORDS = frozenset({"basically", "actually", "literally", "just", "really"})


def strip_conversational_prefix(question: str) -> str:
    words = question.strip().split()
    while words and words[0].strip(",.!?:;").casefold() in GREETING_WORDS:
        words.pop(0)
    return " ".join(words).strip()
