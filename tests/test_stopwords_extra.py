from cortex.stopwords_extra import strip_conversational_prefix


def test_strip_conversational_prefix():
    assert strip_conversational_prefix("Hello, please what is the refund rule?") == "what is the refund rule?"
    assert strip_conversational_prefix("API key rotation?") == "API key rotation?"
