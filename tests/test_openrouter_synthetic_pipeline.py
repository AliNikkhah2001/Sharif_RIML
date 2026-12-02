from src import openrouter_synthetic_pipeline as pipe


def test_normalize_candidate_accepts_pair_prompt():
    assert pipe._normalize_candidate("a blue cup and a red plate") == "a blue cup and a red plate"


def test_normalize_candidate_rejects_bad_forms():
    assert pipe._normalize_candidate("blue cup and red plate") is None
    assert pipe._normalize_candidate("a blue_cup and a red plate") is None


def test_sha_stable():
    assert pipe._sha({"a": 1, "b": 2}) == pipe._sha({"b": 2, "a": 1})
