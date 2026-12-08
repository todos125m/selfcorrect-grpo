import pytest

from selfcorrect.evaluator import EvalResult
from selfcorrect.mutate import candidate_mutants, count_sites, informative_failure, make_mutant, normalize
from selfcorrect.sft_format import code_block, fits, prompt_messages, record_id, to_training_example
from selfcorrect.splits import SPLITS, assign_split, build_splits, hash_bucket, ids_in_split


# ------------------------------------------------------------------------------------------------ splits
EXPECTED_BUCKETS = [0, 1, 0, 0, 1, 0, 1, 0]


def fake_official():
    return {"train": list(range(1000, 1374)), "validation": list(range(2000, 2090)), "test": list(range(3000, 3500)),
            "prompt": list(range(4000, 4010))}


def test_splits_are_deterministic_disjoint_and_cover_every_problem_once():
    a, b = build_splits(0, fake_official()), build_splits(0, fake_official())
    assert a == b
    ts = a["task_split"]
    assert len(ts) == 374 + 90 + 500 + 10
    counts = a["meta"]["counts"]
    assert counts["train_sft"] + counts["train_rl"] == 374 and counts["validation"] == 90 and counts["test"] == 500
    assert counts["excluded"] == 10
    assert 150 < counts["train_sft"] < 224  # roughly balanced hash split
    assert set(ts.values()) <= set(SPLITS)


def test_split_depends_on_seed_but_never_moves_validation_or_test():
    a, b = build_splits(0, fake_official()), build_splits(1, fake_official())
    moved = [t for t in a["task_split"] if a["task_split"][t] != b["task_split"][t]]
    assert moved and all(a["task_split"][t].startswith("train_") for t in moved)


def test_hash_bucket_is_stable_across_runs_and_python_versions():
    # sha256-based (NOT Python's salted hash()): these constants must never change for seed 0
    assert [hash_bucket(t, 0) for t in (601, 602, 603, 604, 605, 606, 607, 608)] == EXPECTED_BUCKETS
    assert assign_split("train", 601, 0) in ("train_sft", "train_rl") and assign_split("test", 1, 0) == "test"


def test_duplicate_ids_across_official_splits_are_rejected():
    with pytest.raises(ValueError):
        build_splits(0, {"train": [1, 2], "validation": [2, 3]})


def test_real_mbpp_split_counts_when_cached():
    try:
        obj = build_splits(0)
    except Exception as exc:
        pytest.skip(f"MBPP revision not in the local cache: {exc}")
    c = obj["meta"]["counts"]
    assert (c["validation"], c["test"], c["excluded"]) == (90, 500, 10) and c["train_sft"] + c["train_rl"] == 374
    assert not set(ids_in_split(obj, "train_sft")) & set(ids_in_split(obj, "train_rl"))


# ------------------------------------------------------------------------------------------------ mutations
REF = "def f(a, b):\n    if a < b and b > 0:\n        return a + b + 1\n    return a - b\n"


def test_normalize_is_idempotent_and_removes_comments_and_tabs():
    messy = "def f(x):\r\n\t# comment\r\n\treturn x+1\r\n"
    n = normalize(messy)
    assert n == "def f(x):\n    return x + 1" and normalize(n) == n


def test_every_candidate_mutant_compiles_differs_and_is_reproducible():
    ms = candidate_mutants(REF, limit=20, seed=3)
    assert ms and len({m.code for m in ms}) == len(ms)
    ref = normalize(REF)
    for m in ms:
        assert m.code != ref
        compile(m.code, "m", "exec")
    assert [m.code for m in candidate_mutants(REF, 20, 3)] == [m.code for m in ms]
    assert [m.code for m in candidate_mutants(REF, 20, 4)] != [m.code for m in ms]


def test_single_site_mutation_is_exactly_one_edit():
    ref = "def f(a, b):\n    return a + b"
    assert count_sites(ref) == 1
    assert make_mutant(ref, 0).code == "def f(a, b):\n    return a - b"
    assert make_mutant(ref, 5) is None


def test_informative_failure_filter():
    ok = lambda **kw: EvalResult(kw.get("p", 0), 1, kw.get("status", "ok"), kw.get("fb", ""), kw.get("fails", []))
    assert informative_failure(ok(fb="0/1 failed", fails=["assert f(1)==2  ->  AssertionError: got 3, expected 2"]))
    assert not informative_failure(ok(p=1))                                       # passes
    assert not informative_failure(ok(status="timeout"))                          # hang
    assert not informative_failure(ok(status="syntax_error", fb="SyntaxError: x"))
    assert not informative_failure(ok(fails=["assert f(1)==2  ->  NameError: name 'x' is not defined"]))
    assert not informative_failure(ok(status="infra_error"))


# ------------------------------------------------------------------------------------------------ format
def test_record_id_is_stable_and_discriminating():
    assert record_id(5, "mutation", "x") == record_id(5, "mutation", "x")
    assert len({record_id(5, "mutation", "x"), record_id(6, "mutation", "x"), record_id(5, "natural", "x"),
                record_id(5, "mutation", "y")}) == 4


def test_training_example_has_context_in_prompt_and_only_the_correction_as_completion():
    rec = {"problem": "P", "initial_text": code_block("def f(): pass"), "feedback": "0/1 failed", "corrected_text": code_block("def f(): return 1")}
    ex = to_training_example(rec)
    roles = [m["role"] for m in ex["prompt"]]
    assert roles == ["user", "assistant", "user"] and ex["prompt"][0]["content"] == "P"
    assert "0/1 failed" in ex["prompt"][2]["content"] and ex["prompt"][1]["content"] == rec["initial_text"]
    assert ex["completion"] == [{"role": "assistant", "content": rec["corrected_text"]}]
    assert prompt_messages("P", "I", "F")[2]["content"].count("F") >= 1


def test_fits_counts_real_tokens_and_rejects_instead_of_truncating(tokenizer):
    short = {"prompt": [{"role": "user", "content": "hi"}], "completion": [{"role": "assistant", "content": "ok"}]}
    long = {"prompt": [{"role": "user", "content": "hi " * 2000}], "completion": [{"role": "assistant", "content": "ok"}]}
    assert fits(tokenizer, short, 128)[0] and not fits(tokenizer, long, 1024)[0]
    assert fits(tokenizer, long, 1024)[1] > 1024
