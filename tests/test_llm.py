import pytest
from types import SimpleNamespace
from cortex.config import Settings
from cortex.llm import resolve_llm_config, GeminiNativeModel


def test_resolve_llm_config_supports_auto_gemini_openai_openrouter():
    assert resolve_llm_config(Settings.from_env({}))["provider"] == "offline"
    g = resolve_llm_config(Settings.from_env({"GEMINI_API_KEY": "g-key"}))
    assert g["provider"] == "gemini"
    assert g["model"] == "gemini-3.5-flash-lite"
    o = resolve_llm_config(Settings.from_env({"LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "or-key", "GEMINI_API_KEY": "g-key"}))
    assert o["provider"] == "openrouter"
    assert "openrouter.ai" in o["base_url"]


def test_gemini_native_model_posts_and_surfaces_real_errors():
    captured = {}

    def ok_post(url, headers, json, timeout):
        captured["url"] = url
        captured["key"] = headers["x-goog-api-key"]
        captured["body"] = json
        return SimpleNamespace(
            status_code=200,
            text="{}",
            json=lambda: {"candidates": [{"content": {"parts": [{"text": "Grounded answer [id]."}]}}]},
        )

    model = GeminiNativeModel(api_key="g-secret", model="gemini-3.5-flash-lite", post_fn=ok_post)
    res = model.invoke([("system", "Be grounded"), ("human", "What is refund?")])
    assert res.content == "Grounded answer [id]."
    assert captured["url"].endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert captured["key"] == "g-secret"
    assert captured["body"]["system_instruction"]["parts"][0]["text"] == "Be grounded"

    def err_post(url, headers, json, timeout):
        return SimpleNamespace(
            status_code=404,
            text='[{"error": {"code": 404, "message": "Model not found."}}]',
            json=lambda: {},
        )

    bad = GeminiNativeModel(api_key="bad", model="old-model", post_fn=err_post)
    with pytest.raises(RuntimeError, match="Model not found"):
        bad.invoke([("human", "hi")])
