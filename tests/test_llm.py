from pydantic import BaseModel

from agent import llm


class Tiny(BaseModel):
    a: int


def test_extract_json_handles_fences_and_think_blocks():
    raw = "<think>hmm {not json}</think>\n```json\n{\"a\": 1}\n```"
    assert Tiny.model_validate_json(llm.extract_json(raw)).a == 1


def test_chat_json_retries_on_bad_output(monkeypatch):
    replies = iter(["not json at all", '{"a": 2}'])
    monkeypatch.setattr(llm, "_post", lambda payload: {"choices": [{"message": {"content": next(replies)}}]})
    assert llm.chat_json("s", "u", Tiny).a == 2


def test_call_budget_guard(monkeypatch):
    monkeypatch.setenv("MAX_LLM_CALLS", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    llm.usage["calls"] = 1
    try:
        llm._post({})
        raise AssertionError("budget guard did not trigger")
    except RuntimeError as e:
        assert "budget" in str(e)
    finally:
        llm.reset_usage()
