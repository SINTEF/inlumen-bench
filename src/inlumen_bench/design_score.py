"""Design scores against ServiceCraft's reference task graph (operator side only).

ServiceCraft has no reviewed semantic task mapping yet, so this uses a simple,
deterministic and inspectable rule: a generated task matches a reference task
when it writes at least one of the same artifacts. Mandatory artifact names are
given in the prompt, so this anchors tasks without any judgement calls. The
scores are labelled provisional until a reviewed mapping procedure exists.

The reference graph is read here, after generation; it is never shown to a method.
"""

from __future__ import annotations

from .design import edges

METHOD = "artifact-anchored@1 (provisional)"


def score(design: dict, reference: dict) -> dict:
    ref_outputs = {t["id"]: set(t["outputs"]) for t in reference["tasks"]}
    gen_outputs = {t["id"]: set(t.get("outputs", [])) for t in design.get("tasks", [])}

    matches = {g: sorted(r for r, routs in ref_outputs.items() if gouts & routs)
               for g, gouts in gen_outputs.items()}
    ref_to_gen: dict[str, list[str]] = {r: [] for r in ref_outputs}
    for g, refs in matches.items():
        for r in refs:
            ref_to_gen[r].append(g)
    one_to_one = {r: gs[0] for r, gs in ref_to_gen.items() if len(gs) == 1 and len(matches[gs[0]]) == 1}

    ref_edges = {(s, d) for s, d, _ in edges(reference)}
    gen_edges = {(s, d) for s, d, _ in edges(design)}
    gen_to_ref = {g: r for r, g in one_to_one.items()}
    # Reference edges whose two ends map one-to-one and are connected in the design.
    found = {(s, d) for s, d in ref_edges
             if s in one_to_one and d in one_to_one and (one_to_one[s], one_to_one[d]) in gen_edges}
    mapped_gen_edges = {(s, d) for s, d in gen_edges if s in gen_to_ref and d in gen_to_ref}
    extra = {(s, d) for s, d in mapped_gen_edges if (gen_to_ref[s], gen_to_ref[d]) not in ref_edges}

    # Bindings: which input file each component reads (Source → component), compared
    # for reference components that map one-to-one.
    ref_bindings = {(t["id"], i) for t in reference["tasks"] for i in t.get("inputs", []) if i.startswith("input:")}
    gen_inputs = {t["id"]: {i for i in t.get("inputs", []) if i.startswith("input:")}
                  for t in design.get("tasks", [])}
    found_bindings = {(r, i) for r, i in ref_bindings if r in one_to_one and i in gen_inputs[one_to_one[r]]}
    extra_bindings = sorted(f"{gen_to_ref[g]}<-{i.split(':', 1)[1]}" for g, items in gen_inputs.items()
                            if g in gen_to_ref for i in items if (gen_to_ref[g], i) not in ref_bindings)

    ref_artifacts = set().union(*ref_outputs.values()) if ref_outputs else set()
    gen_artifacts = set().union(*gen_outputs.values()) if gen_outputs else set()
    n_ref, n_gen = len(ref_outputs), len(gen_outputs)
    result = {
        "method": METHOD,
        "reference_tasks": n_ref,
        "design_tasks": n_gen,
        "task_count_delta": n_gen - n_ref,
        "artifact_coverage": _ratio(len(ref_artifacts & gen_artifacts), len(ref_artifacts)),
        "task_recall": _ratio(sum(1 for gs in ref_to_gen.values() if gs), n_ref),
        "task_one_to_one": _ratio(len(one_to_one), n_ref),
        "split_tasks": sorted(r for r, gs in ref_to_gen.items() if len(gs) > 1),
        "merged_tasks": sorted(g for g, rs in matches.items() if len(rs) > 1),
        "unmatched_design_tasks": sorted(g for g, rs in matches.items() if not rs),
        "dependency_recall": _ratio(len(found), len(ref_edges)),
        "dependency_extra": len(extra),
        "missing_dependencies": sorted(f"{s}->{d}" for s, d in ref_edges - found),
        "extra_dependencies": sorted(f"{gen_to_ref[s]}->{gen_to_ref[d]}" for s, d in extra),
        "missing_components": sorted(r for r, gs in ref_to_gen.items() if not gs),
        "missing_artifacts": sorted(ref_artifacts - gen_artifacts),
        "binding_recall": _ratio(len(found_bindings), len(ref_bindings)),
        "missing_bindings": sorted(f"{r}<-{i.split(':', 1)[1]}" for r, i in ref_bindings - found_bindings),
        "extra_bindings": extra_bindings,
    }
    result["design_correct"] = int(
        len(one_to_one) == n_ref == n_gen and len(found) == len(ref_edges) and not extra
        and len(mapped_gen_edges) == len(gen_edges))
    result.update(functional(design, reference))
    return result


FUNCTIONAL_METHOD = "lineage@1 (provisional)"


def _ancestors(design: dict) -> tuple[dict[str, str], dict[str, set[str]], bool]:
    """Artifact → producing task; task → everything upstream of it (inputs, artifacts and
    `task:<id>` entries), at any distance; and whether the design has a cycle."""
    tasks = {t["id"]: t for t in design.get("tasks", [])}
    made = {out: t["id"] for t in tasks.values() for out in t.get("outputs", [])}
    memo: dict[str, set[str]] = {}
    cyclic = False

    def walk(tid: str, path: tuple[str, ...]) -> set[str]:
        nonlocal cyclic
        if tid in memo:
            return memo[tid]
        found: set[str] = set()
        for item in tasks[tid].get("inputs", []):
            found.add(item)
            upstream = made.get(item)
            if upstream is None or upstream == tid:
                continue
            if upstream in path:
                cyclic = True
                continue
            found.add(f"task:{upstream}")
            found |= walk(upstream, path + (tid,))
        memo[tid] = found
        return found

    for tid in tasks:
        walk(tid, (tid,))
    return made, memo, cyclic


def _reach(design: dict, reference_artifacts: set[str]) -> dict[str, set[str]]:
    """Task → what it reads directly, plus what it reads through extra steps only: the walk
    upstream goes on through artifacts the reference doesn't have and stops at reference
    artifacts and input files (a Dagster step gets only its direct inputs, so an inserted
    validation step passes data on, while another reference artifact is not the same data)."""
    tasks = {t["id"]: t for t in design.get("tasks", [])}
    made = {out: t["id"] for t in tasks.values() for out in t.get("outputs", [])}
    reach: dict[str, set[str]] = {}
    for tid in tasks:
        found, stack, seen = set(), list(tasks[tid].get("inputs", [])), set()
        while stack:
            item = stack.pop()
            if item in seen:
                continue
            seen.add(item)
            found.add(item)
            upstream = made.get(item)
            if upstream is not None and upstream != tid and item not in reference_artifacts:
                stack.extend(tasks[upstream].get("inputs", []))
        reach[tid] = found
    return reach


def functional(design: dict, reference: dict) -> dict:
    """Same data lineage as the reference, whatever the steps look like.

    1. coverage: every reference artifact is written by some generated task;
    2. lineage completeness: for every reference artifact, the generated task that writes it
       reads every input file and artifact that the reference task writing it reads, either
       directly, through extra steps only (an inserted validation or join step), or as its own
       output (a merged task);
    3. lineage soundness: no reference artifact depends on a reference artifact whose task
       is not upstream of its own reference task (one computed after it, or on an
       independent branch). Checked per task, so co-products of an upstream task (a model
       file next to its predictions) are fine. A generated task may merge reference tasks
       that lie on one chain; merging tasks of independent branches joins them, which the
       prompts forbid, so it fails. No cycles.

    Extra steps, merged steps (along a chain) and split steps pass when the lineage holds."""
    ref_made, ref_anc, _ = _ancestors(reference)
    gen_made, gen_anc, cyclic = _ancestors(design)
    gen_reach = _reach(design, set(ref_made))
    ref_tasks = {t["id"]: t for t in reference.get("tasks", [])}
    gen_tasks = {t["id"]: t for t in design.get("tasks", [])}

    def ref_upstream(task_id: str) -> set[str]:
        return {x[5:] for x in ref_anc.get(task_id, set()) if x.startswith("task:")}

    deps_total = deps_found = binds_total = binds_found = 0
    missing_lineage, unsound = [], []
    for artifact, task_id in sorted(ref_made.items()):
        producer = gen_made.get(artifact)
        for item in ref_tasks[task_id].get("inputs", []):
            is_input = item.startswith("input:")
            ok = producer is not None and (item in gen_reach.get(producer, set())
                                           or item in gen_tasks[producer].get("outputs", []))
            if is_input:
                binds_total, binds_found = binds_total + 1, binds_found + ok
            else:
                deps_total, deps_found = deps_total + 1, deps_found + ok
            if not ok:
                missing_lineage.append(f"{artifact}<-{item.split(':', 1)[-1]}")
        if producer is None:
            continue
        merged = {ref_made[o] for o in gen_tasks[producer].get("outputs", []) if o in ref_made}
        if any(a != b and a not in ref_upstream(b) and b not in ref_upstream(a) for a in merged for b in merged):
            unsound.append(f"{producer} merges independent branches {sorted(merged)}")
        allowed = merged.union(*(ref_upstream(m) for m in merged))
        upstream = {x for x in gen_anc.get(producer, set()) if x in ref_made}
        unsound.extend(f"{artifact}<-{item}" for item in sorted(upstream) if ref_made[item] not in allowed)
    coverage = all(a in gen_made for a in ref_made)
    result = {
        "functional_method": FUNCTIONAL_METHOD,
        "lineage_dependency_recall": _ratio(deps_found, deps_total),
        "lineage_binding_recall": _ratio(binds_found, binds_total),
        "missing_lineage": missing_lineage,
        "unsound_lineage": sorted(set(unsound)),
        "cyclic": cyclic,
    }
    result["functional_correct"] = int(coverage and not missing_lineage and not unsound and not cyclic)
    return result


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None
