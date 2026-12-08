"""GRPOTrainer subclass with stage-wise (per-token) advantages. Targets TRL v1.16.0.

What is reused from TRL 1.16.0 (verified in its source):
    * ``rollout_func`` hook and the ``env_mask`` extra field (becomes ``tool_mask``; loss mask = completion_mask * tool_mask)
    * ``_compute_loss`` accepts advantages of shape (B, T) ("to support subclasses that provide advantages with
      shape (B, T)") -> clipping is applied per token with the token's own advantage
    * ``old_per_token_logps`` / clipping (epsilon_low/high) / KL (beta) / loss normalisation
What is custom:
    * ``TwoStageRollout`` (generation of y1 -> feedback -> y2 with an exact token layout)
    * overriding ``_generate_and_score_completions`` only to replace the (B,) advantages by the (B,T) matrix
Limitations: single process only; HF generation (no vLLM); the private ``_generate_and_score_completions``
method is an internal of TRL 1.16.0 and may change in other versions (pin the version).
"""

from __future__ import annotations

import math

import torch
from trl import GRPOTrainer

from .advantages import RewardConfig, reward_components, token_advantages, two_stage_advantages
from .diagnostics import correction_metrics
from .rollout import TwoStageRollout


class TwoStageGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, rollout: TwoStageRollout, reward_cfg: RewardConfig | None = None, **kwargs):
        if kwargs.get("rollout_func") is not None or kwargs.get("environment_factory") is not None or kwargs.get("tools"):
            raise ValueError("TwoStageGRPOTrainer owns generation; do not pass rollout_func/environment_factory/tools")
        super().__init__(*args, rollout_func=rollout, **kwargs)
        self.reward_cfg = reward_cfg or RewardConfig()
        self._rollout = rollout
        self._last_t = dict(rollout.t)
        rollout.cfg.train_first_turn = self.reward_cfg.train_first_turn  # one source of truth for the loss mask of y1
        if self.accelerator.num_processes != 1:
            raise NotImplementedError("per-problem groups are built locally; multi-process needs a gather step")
        if self.args.mask_truncated_completions:
            raise ValueError("mask_truncated_completions would mask y1 as well when only y2 is cut; handle "
                             "truncation via RolloutConfig.truncated_policy instead")
        if self.use_vllm:
            raise NotImplementedError("TwoStageRollout generates with HF generate; vLLM is not wired in")
        if self.args.num_generations != rollout.cfg.rows_per_problem:
            raise ValueError("num_generations must equal group_size * revisions_per_attempt")

    # ------------------------------------------------------------------
    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        output["advantages"] = self._stagewise_advantages(inputs, output)
        return output

    def _stagewise_advantages(self, inputs, output) -> torch.Tensor:
        cfg, rc = self.reward_cfg, self._rollout.cfg
        G, K = rc.group_size, rc.revisions_per_attempt
        B, C = output["completion_ids"].shape
        if len(inputs) != B:
            raise RuntimeError("inputs/output batch mismatch")

        # rows of each problem, indexed by (g, k)
        rows: dict[int, dict[tuple[int, int], int]] = {}
        for i, inp in enumerate(inputs):
            rows.setdefault(int(inp["x_index"]), {})[(int(inp["g"]), int(inp["k"]))] = i

        a1_row, a2_row = [0.0] * B, [0.0] * B
        n_zero_groups = n_groups = 0
        for x, grid in rows.items():
            if len(grid) != G * K:
                raise RuntimeError(f"problem {x}: expected {G*K} rows, got {len(grid)}")
            rho1 = torch.tensor([inputs[grid[(g, 0)]]["rho1"] for g in range(G)], dtype=torch.float64)
            rho2 = torch.tensor([[inputs[grid[(g, k)]]["rho2"] for k in range(K)] for g in range(G)], dtype=torch.float64)
            len2 = torch.tensor([[inputs[grid[(g, k)]]["len_y2"] for k in range(K)] for g in range(G)], dtype=torch.float64)
            a1, a2 = two_stage_advantages(rho1, rho2, len2, float(rc.max_new_tokens_y2), cfg)
            if cfg.stage2_baseline == "per_prefix":  # one stage-2 group per first attempt
                n_zero_groups += int((a2.abs().sum(dim=-1) == 0).sum())
                n_groups += G
            else:  # one pooled stage-2 group per problem
                n_zero_groups += int(a2.abs().sum() == 0)
                n_groups += 1
            for g in range(G):
                for k in range(K):
                    a1_row[grid[(g, k)]] = float(a1[g])
                    a2_row[grid[(g, k)]] = float(a2[g, k])

        len_y1 = [int(i["len_y1"]) for i in inputs]
        len_fb = [int(i["len_fb"]) for i in inputs]
        len_y2 = [int(i["len_y2"]) for i in inputs]
        adv = token_advantages(C, len_y1, len_fb, len_y2, a1_row, a2_row).to(output["completion_ids"].device)

        # alignment guard: the three spans must tile the valid completion exactly
        valid = output["completion_mask"].sum(dim=1).cpu().tolist()
        for i, (a, b, c) in enumerate(zip(len_y1, len_fb, len_y2)):
            if a + b + c != valid[i]:
                raise RuntimeError(f"row {i}: span lengths {a}+{b}+{c} != completion length {valid[i]}")

        self._log_stage_metrics(inputs, n_zero_groups, n_groups)
        return adv

    def _log_stage_metrics(self, inputs, n_zero_groups: int, n_groups: int):
        mode = "train" if self.model.training else "eval"
        m = correction_metrics([i["rho1"] for i in inputs], [i["rho2"] for i in inputs])
        for key in ("acc1", "acc2", "fix_rate", "break_rate", "mean_rho1", "mean_rho2"):
            if key in m and not math.isnan(m[key]):
                self._metrics[mode][f"selfcorrect/{key}"].append(m[key])
        self._metrics[mode]["selfcorrect/frac_zero_var_stage2_groups"].append(n_zero_groups / max(n_groups, 1))
        self._metrics[mode]["selfcorrect/frac_unscorable"].append(
            sum(math.isnan(i["rho1"]) or math.isnan(i["rho2"]) for i in inputs) / len(inputs)
        )
        self._metrics[mode]["selfcorrect/evaluator_calls"].append(float(self._rollout.n_exec))
        for k, v in self._rollout.t.items():  # wall seconds spent in this generation batch, per phase
            self._metrics[mode][f"rollout_time/{k}_s"].append(v - self._last_t[k])
        self._last_t = dict(self._rollout.t)
        # reward components, reported separately (means over scorable samples)
        rc, rcfg = self._rollout.cfg, self.reward_cfg
        G, K = rc.group_size, rc.revisions_per_attempt
        by_x: dict[int, dict] = {}
        for i in inputs:
            by_x.setdefault(int(i["x_index"]), {})[(int(i["g"]), int(i["k"]))] = i
        acc = {"correctness": [], "delta_term": [], "length_cost": []}
        for grid in by_x.values():
            r1 = torch.tensor([grid[(g, 0)]["rho1"] for g in range(G)], dtype=torch.float64)
            r2 = torch.tensor([[grid[(g, k)]["rho2"] for k in range(K)] for g in range(G)], dtype=torch.float64)
            l2 = torch.tensor([[grid[(g, k)]["len_y2"] for k in range(K)] for g in range(G)], dtype=torch.float64)
            for name, t in reward_components(r1, r2, l2, float(rc.max_new_tokens_y2), rcfg).items():
                v = t[~torch.isnan(t)]
                if v.numel():
                    acc[name].append(v.mean().item())
        for name, vals in acc.items():
            if vals:
                self._metrics[mode][f"reward_component/{name}"].append(sum(vals) / len(vals))
        for stage in ("1", "2"):
            st = [i[f"status{stage}"] for i in inputs]
            for kind in ("no_code", "truncated", "syntax_error", "timeout", "load_error"):
                self._metrics[mode][f"status{stage}/{kind}"].append(sum(1 for x in st if x == kind) / len(st))
