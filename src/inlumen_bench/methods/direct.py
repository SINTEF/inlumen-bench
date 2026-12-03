"""Direct one-shot baseline: one request for the whole bundle, no repair."""

from __future__ import annotations

import json

from .base import BUNDLE_INSTRUCTIONS, EpisodeContext, Method, MethodResult, parse_bundle, write_bundle

SYSTEM = """\
You are an expert data engineer. Write executable local Dagster code that implements
the task exactly as specified. Follow the runtime and submission contract precisely.

Follow every value the task states exactly: split fractions, seeds, hyperparameters,
thresholds, cluster counts, bin counts and names. Implement a standard operation with the
library function that provides it, not a hand-written equivalent, so results are
reproducible: for example scikit-learn's train_test_split(..., test_size=..., random_state=...,
stratify=y) for a stratified split, StandardScaler, KMeans(n_clusters=..., random_state=...,
n_init=...). Write tabular outputs in a deterministic row order: the order the task states;
otherwise sorted by the entity identifier column (such as a *_id key), or by the grouping keys
for aggregated tables."""


class Direct(Method):
    name = "direct"
    version = "1.2"

    def generate(self, ctx: EpisodeContext) -> MethodResult:
        user = [f"# Task\n\n{ctx.prompt}"]
        if ctx.design is not None:
            design = json.dumps(ctx.design, indent=1)
            (ctx.work_dir / "design.json").write_text(design)
            user.append("# Pipeline design\n\nImplement this task graph: one Dagster asset per task, named "
                        f"after the task id, reading and writing exactly these artifacts.\n\n```json\n{design}\n```")
        elif ctx.provided_graph:
            user.append(f"# Provided task graph (`provided_graph.json`)\n\n```json\n{ctx.provided_graph}```")
        user.append(f"# Runtime and submission contract\n\n{ctx.contract}")
        user.append(f"# Output format\n\n{BUNDLE_INSTRUCTIONS}")
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n\n".join(user)},
        ]
        # Exactly what the baseline receives, for the matched comparison (RQ3).
        (ctx.work_dir / "request-0.json").write_text(json.dumps(messages, indent=1))
        details = ctx.details
        details["conditions"] = {"phase": "implementation", "baseline": True, "repair": False,
                                 "max_repair_attempts": 0, "retries_allowed": 0,
                                 "receives": "requirements, composition graph and runtime contract"}
        ctx.events.emit("phase_started", phase="codegen")
        ctx.events.emit("stage_started", stage="one-shot generation")
        result = ctx.llm.chat(messages, purpose="generate_bundle")
        (ctx.work_dir / "response-0.md").write_text(result.text)
        if getattr(result, "reasoning", ""):
            (ctx.work_dir / "reasoning-0.md").write_text(result.reasoning)

        files = parse_bundle(result.text)
        usage = result.usage or {}
        attempt = {"attempts": 1, "repairs": 0, "first_passing_attempt": None, "initial_valid": None,
                   "final_valid": None, "recovered_by_repair": False,
                   "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}
        if "definitions.py" not in files:
            cut_off = result.finish_reason in ("length", "max_tokens")
            reason = ("reply was cut off at the output limit and contained no definitions.py" if cut_off
                      else "response contained no definitions.py")
            details["implementation"] = {**attempt, "final_failure_reason": reason,
                                         "final_failure_category": "budget" if cut_off else "format"}
            return MethodResult(
                "generation_failed",
                error=reason,
                counters={"model_requests": 1, "code_producing_requests": 1},
                details=details,
            )
        details["implementation"] = attempt
        checkpoint = write_bundle(files, ctx.submission_dir)
        ctx.events.emit("checkpoint", kind="final", sha256=checkpoint, files=sorted(files))
        return MethodResult(
            "generated",
            checkpoints=[{"kind": "final", "sha256": checkpoint}],
            counters={"model_requests": 1, "code_producing_requests": 1, "repairs": 0},
            details=details,
        )
