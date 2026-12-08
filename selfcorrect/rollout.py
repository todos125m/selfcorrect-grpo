"""Two-stage rollout for ``GRPOTrainer(rollout_func=...)`` (TRL v1.16.0).

TRL contract used here (verified in trl/trainer/grpo_trainer.py of v1.16.0, ``_generate``):
    output = rollout_func(prompts, trainer)       # prompts: list of the (repeated) prompts of this process
    output must contain  "prompt_ids", "completion_ids", "logprobs"  (one list per row);
    an optional "env_mask" (1 = model token, 0 = external token) is used as the loss mask for external text;
    every other key is forwarded to the reward functions and merged into the ``inputs`` rows.

Completion layout of one row (token level)
    [ y1 tokens (ends with EOS) | feedback tokens (user turn + assistant header) | y2 tokens (ends with EOS) ]
    env_mask:   1 on y1 (only for k == 0 rows, see below), 0 on feedback, 1 on y2
    logprobs:   log pi_old(token) at sampling time on y1/y2 positions, 0.0 on feedback positions

Group structure: num_generations = G * K rows per problem, ordered (g, k) with k fastest. All K rows of a
given g share the same y1 tokens; y1 is trained through row k == 0 only (env_mask 0 on y1 for k > 0) so that
each distinct y1 contributes to the loss exactly once.

NOTE: the task registry is needed because rollout_func receives only prompts, not the other dataset columns.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .evaluator import CodeEvaluator, EvalResult, extract_code


@dataclass
class Task:
    prompt: list[dict]  # chat messages shown to the model (problem statement + answer-format instruction)
    public_tests: list[str]  # visible to the feedback channel
    private_tests: list[str]  # hidden: used ONLY for rewards / evaluation, never shown to the model
    setup_code: str = ""  # executed before the candidate code (e.g. MBPP helper classes/imports)


def prompt_key(prompt: Any) -> str:
    return json.dumps(prompt, sort_keys=True, ensure_ascii=False)


class TaskRegistry:
    def __init__(self, tasks: Sequence[Task]):
        self._by_key: dict[str, Task] = {}
        for t in tasks:
            key = prompt_key(t.prompt)
            if key in self._by_key:
                raise ValueError("duplicate prompt in task registry; prompts must be unique to identify tests")
            self._by_key[key] = t

    @classmethod
    def from_records(cls, records: Sequence[dict]) -> "TaskRegistry":
        return cls([Task(r["prompt"], list(r["public_tests"]), list(r["private_tests"]), r.get("setup_code", ""))
                    for r in records])

    def get(self, prompt: Any) -> Task:
        try:
            return self._by_key[prompt_key(prompt)]
        except KeyError as exc:
            raise KeyError("prompt not found in TaskRegistry (was the dataset modified after registration?)") from exc


@dataclass
class RolloutConfig:
    group_size: int = 4  # G: first attempts per problem
    revisions_per_attempt: int = 2  # K: revisions per first attempt
    max_new_tokens_y1: int = 256
    max_new_tokens_y2: int = 256
    temperature: float = 1.0
    feedback_max_chars: int = 600
    truncated_policy: str = "fail"  # "fail": rho=0 | "exclude": rho=NaN (sample unscorable)
    train_first_turn: bool = True  # False: y1 tokens are never in the loss (revision-only training)
    revise_instruction: str = (
        "Here are the results of running the public tests on your solution:\n{feedback}\n\n"
        "Write a corrected, complete solution in a single ```python code block."
    )

    @property
    def rows_per_problem(self) -> int:
        return self.group_size * self.revisions_per_attempt


def build_feedback_ids(tokenizer, prompt_messages: list[dict], y1_text: str, feedback_user_text: str,
                       y1_ended_with_eos: bool, eos_id: int) -> list[int]:
    """Token ids that connect y1 to the second generation: [eos if y1 was cut] + closing trailer of the
    assistant turn + user turn with the feedback + assistant generation header.

    Works for any chat template that is prefix-preserving when a turn is appended; this is asserted.
    """
    msgs_a = prompt_messages + [{"role": "assistant", "content": y1_text}]
    msgs_b = msgs_a + [{"role": "user", "content": feedback_user_text}]
    text_a = tokenizer.apply_chat_template(msgs_a, tokenize=False, add_generation_prompt=False)
    text_b = tokenizer.apply_chat_template(msgs_b, tokenize=False, add_generation_prompt=True)
    if not text_b.startswith(text_a):
        raise ValueError("chat template is not prefix-preserving when appending a user turn; cannot build "
                         "a token-exact second-stage context")
    ids_a = tokenizer(text_a, add_special_tokens=False)["input_ids"]
    tail_ids = tokenizer(text_b[len(text_a):], add_special_tokens=False)["input_ids"]
    if eos_id not in ids_a:
        raise ValueError("assistant turn does not contain the EOS token; unsupported chat template")
    last_eos = max(i for i, t in enumerate(ids_a) if t == eos_id)
    trailer = ids_a[last_eos + 1:]  # e.g. "\n" after <|im_end|>
    head = [] if y1_ended_with_eos else [eos_id]
    return head + trailer + tail_ids


class TwoStageRollout:
    """Callable passed as ``rollout_func``. Holds the evaluator and the task registry."""

    def __init__(self, registry: TaskRegistry, evaluator: CodeEvaluator, cfg: RolloutConfig):
        self.registry = registry
        self.evaluator = evaluator
        self.cfg = cfg
        self.n_exec = 0  # number of evaluator calls (cost accounting)
        self.t = {"generate": 0.0, "logprobs": 0.0, "evaluate": 0.0}  # cumulative wall seconds per phase

    # ------------------------------------------------------------------ generation helpers
    def _sample(self, trainer, contexts: list[list[int]], max_new: int):
        t0 = time.perf_counter()
        try:
            return self._sample_impl(trainer, contexts, max_new)
        finally:
            self.t["generate"] += time.perf_counter() - t0

    @torch.no_grad()
    def _sample_impl(self, trainer, contexts: list[list[int]], max_new: int):
        """Sample one continuation per context. Returns list of (gen_ids_including_eos, ended_with_eos)."""
        tok = trainer.processing_class
        model = trainer.accelerator.unwrap_model(trainer.model)
        was_training = model.training
        model.eval()
        eos_ids = set(getattr(trainer, "eos_token_ids", None) or [tok.eos_token_id])
        pad_id = tok.pad_token_id
        results: list[tuple[list[int], bool]] = []
        try:
            max_len = max(len(c) for c in contexts)
            ids = torch.full((len(contexts), max_len), pad_id, dtype=torch.long)
            att = torch.zeros((len(contexts), max_len), dtype=torch.long)
            for i, c in enumerate(contexts):  # left padding
                ids[i, max_len - len(c):] = torch.tensor(c)
                att[i, max_len - len(c):] = 1
            dev = next(model.parameters()).device
            out = model.generate(
                input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new, do_sample=True,
                temperature=self.cfg.temperature, top_k=0, top_p=1.0, repetition_penalty=1.0,
                pad_token_id=pad_id, eos_token_id=sorted(eos_ids), use_cache=True,
            )
            gen = out[:, max_len:].cpu().tolist()
        finally:
            if was_training:
                model.train()
        for g in gen:
            cut, ended = len(g), False
            for j, t in enumerate(g):
                if t in eos_ids:
                    cut, ended = j + 1, True
                    break
            results.append((g[:cut], ended))
        return results

    def _logprobs(self, trainer, context: list[int], gen: list[int]) -> list[float]:
        t0 = time.perf_counter()
        try:
            return self._logprobs_impl(trainer, context, gen)
        finally:
            self.t["logprobs"] += time.perf_counter() - t0

    @torch.no_grad()
    def _logprobs_impl(self, trainer, context: list[int], gen: list[int]) -> list[float]:
        """log pi(gen_j | context, gen_<j) under the sampling distribution softmax(logits / T)."""
        model = trainer.accelerator.unwrap_model(trainer.model)
        was_training = model.training
        model.eval()
        try:
            dev = next(model.parameters()).device
            seq = torch.tensor([context + gen], device=dev)
            logits = model(input_ids=seq).logits[0].float() / self.cfg.temperature
            logp = torch.log_softmax(logits, dim=-1)
            start = len(context) - 1
            idx = torch.tensor(gen, device=dev)
            lp = logp[start:start + len(gen)].gather(-1, idx[:, None]).squeeze(-1)
            return lp.cpu().tolist()
        finally:
            if was_training:
                model.train()

    # ------------------------------------------------------------------ scoring helpers
    def _score(self, text: str, ended: bool, tests: Sequence[str], want_feedback: bool, setup: str = "") -> EvalResult:
        t0 = time.perf_counter()
        try:
            return self._score_impl(text, ended, tests, want_feedback, setup)
        finally:
            self.t["evaluate"] += time.perf_counter() - t0

    def _score_impl(self, text: str, ended: bool, tests: Sequence[str], want_feedback: bool, setup: str = "") -> EvalResult:
        self.n_exec += 1
        if not ended:  # truncated generation
            fb = "Your previous answer was cut off before it was complete." if want_feedback else ""
            status = "truncated"
            if self.cfg.truncated_policy == "exclude":
                return EvalResult(0, len(tests), "infra_error", fb)  # NaN rate -> excluded
            return EvalResult(0, len(tests), status, fb)
        code = extract_code(text)
        if code is not None and setup:
            code = setup + "\n" + code
        return self.evaluator.evaluate(
            code, tests, want_feedback=want_feedback, feedback_max_chars=self.cfg.feedback_max_chars
        )

    # ------------------------------------------------------------------ rollout_func
    def __call__(self, prompts: list, trainer) -> dict:
        cfg = self.cfg
        tok = trainer.processing_class
        M = cfg.rows_per_problem
        if trainer.args.num_generations != M:
            raise ValueError(f"num_generations ({trainer.args.num_generations}) must equal G*K = {M}")
        if len(prompts) % M != 0:
            raise ValueError("number of prompts is not a multiple of G*K")
        eos_id = tok.eos_token_id
        eos_ids = set(getattr(trainer, "eos_token_ids", None) or [eos_id])

        keys = ("prompt_ids", "completion_ids", "logprobs", "env_mask")
        out: dict[str, list] = {k: [] for k in keys}
        extras: dict[str, list] = {k: [] for k in (
            "x_index", "g", "k", "rho1", "rho2", "pub1", "status1", "status2",
            "len_y1", "len_fb", "len_y2", "y1_ended", "y2_ended", "y1_text", "y2_text")}

        for b in range(0, len(prompts), M):
            block = prompts[b:b + M]
            if any(prompt_key(p) != prompt_key(block[0]) for p in block):
                raise ValueError("rows of one group are not identical prompts; unexpected sampler ordering")
            task = self.registry.get(block[0])
            prompt_text = tok.apply_chat_template(task.prompt, tokenize=False, add_generation_prompt=True)
            prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]

            # ---- stage 1: G first attempts, scored on hidden tests; feedback from public tests only
            y1s = self._sample(trainer, [prompt_ids] * cfg.group_size, cfg.max_new_tokens_y1)
            stage1 = []
            for gen, ended in y1s:
                text = tok.decode(gen, skip_special_tokens=True)
                priv = self._score(text, ended, task.private_tests, False, task.setup_code)
                pub = self._score(text, ended, task.public_tests, True, task.setup_code)
                fb_user = cfg.revise_instruction.format(feedback=pub.feedback)
                fb_ids = build_feedback_ids(tok, task.prompt, text, fb_user, ended, eos_id)
                stage1.append(dict(gen=gen, ended=ended, text=text, priv=priv, pub=pub, fb_ids=fb_ids))

            # ---- stage 2: K revisions per first attempt
            ctxs, owners = [], []
            for g, s in enumerate(stage1):
                for _ in range(cfg.revisions_per_attempt):
                    ctxs.append(prompt_ids + s["gen"] + s["fb_ids"])
                    owners.append(g)
            y2s = self._sample(trainer, ctxs, cfg.max_new_tokens_y2)

            lp1 = [self._logprobs(trainer, prompt_ids, s["gen"]) for s in stage1]
            for row, ((gen2, ended2), g, ctx) in enumerate(zip(y2s, owners, ctxs)):
                k = row % cfg.revisions_per_attempt
                s = stage1[g]
                text2 = tok.decode(gen2, skip_special_tokens=True)
                priv2 = self._score(text2, ended2, task.private_tests, False, task.setup_code)
                lp2 = self._logprobs(trainer, ctx, gen2)
                len1, lenf, len2 = len(s["gen"]), len(s["fb_ids"]), len(gen2)
                out["prompt_ids"].append(prompt_ids)
                out["completion_ids"].append(s["gen"] + s["fb_ids"] + gen2)
                out["logprobs"].append(lp1[g] + [0.0] * lenf + lp2)
                out["env_mask"].append([1 if (k == 0 and cfg.train_first_turn) else 0] * len1 + [0] * lenf + [1] * len2)
                for name, val in (
                    ("x_index", b // M), ("g", g), ("k", k), ("rho1", s["priv"].rate), ("rho2", priv2.rate),
                    ("pub1", s["pub"].rate), ("status1", s["priv"].status),
                    ("status2", priv2.status), ("len_y1", len1), ("len_fb", lenf), ("len_y2", len2),
                    ("y1_ended", s["ended"]), ("y2_ended", ended2), ("y1_text", s["text"]), ("y2_text", text2),
                ):
                    extras[name].append(val)
        out.update(extras)
        if torch.cuda.is_available():  # release the allocator cache left by generation/logprob passes before the training forward
            torch.cuda.empty_cache()  # (measured: reserved memory peaked at 8.6-9.7 GB > 8 GB device total in 15-step runs without it)
        return out
