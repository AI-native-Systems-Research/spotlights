# Changelog

## v0.1.3

- **Version metadata:** `pyproject.toml` and `spotlights_engine.__version__` now report the release version. v0.1.1 and v0.1.2 were tagged without a version bump and still report `0.1.0`.

## v0.1.2

- **apply / prep-evolve: module-qualified symbols no longer refused as stale** (#115). The staleness gate drops a prefix equal to the file's own dotted module path, only when the next component names something the module defines at top level; a class named like its file keeps its container, so ambiguous cases still fail closed.

## v0.1.1

- **`report`** renders a finished run directory into one self-contained `experiment.html` (inlined CSS/JS, every chart paired with a table view), folding in the ranking, evolve and apply artifacts when they exist.

## v0 — first release (v0.1.0)

The first end-to-end version: point it at a repo and a goal, get a ranked, browsable map of the few places worth optimizing, each with evidence-backed proposals.

### Engine — `spotlights-engine`

- **Structural map** — static analysis extracts the repo's module tree.
- **Candidate discovery** — per module, picks the functions and code regions most worth investigating for the stated objective.
- **Deep research** — per module, retrieves findings from the web, arXiv, blogs, and docs.
- **Proposals** — turns findings into concrete change proposals with citations, plus a second agent pass for proposals the literature doesn't cover.
- **`SpotlightReport` output pydantic model** — the full Spotlights output.
- **Module scoping** — `--include` limits a run to the modules you name (slash-form, e.g. `vllm/v1/kv_offload`). Nothing outside the scope is extracted or researched. Narrower scope reduces run time and cost.
- **Cost tracking** — `run_manifest.json` records provenance, token usage, and price.
- **`prep-evolve`** — packages a chosen candidate as a ready-to-run bundle for an external evolver (skydiscover, coral, nous).
- **`apply`** — one Claude Code session turns a candidate into a reviewable patch.
- **`report`** — renders a finished run directory into one self-contained `experiment.html`: inlined CSS/JS, no external assets, every chart paired with a table view. Folds in the ranking, evolve and apply artifacts when they exist.

### Skills

- **`/spotlights-objective-setting`** — interview that turns a vague goal into ready-to-paste `--objective` / `--hint` flags.
- **`/spotlights-sort-candidates`** — ranks a finished run's candidates by estimated impact into `sorted_candidates.md` / `.json`.
- **`/spotlights-share-candidates`** — packages the top-N candidates into a self-contained offline ZIP.
- **`/spotlights-apply-candidate`** — drives `spotlights-engine apply` in-session.

### Paper

- **[Spotlights: Discovering Improvement Opportunities in Software Repositories](https://arxiv.org/abs/2609.20446)** (arXiv:2609.20446) — the method behind this release: the module map, the successive agent reviews that narrow it to candidates, and the evaluation across four domains.

### Known limitations

- **Some candidates will be irrelevant to your setup.** v0 reasons over the code as written and knows nothing about your workload or configuration, so it can surface candidates in paths your deployment never executes — a disabled backend, an unset feature flag, another platform's code. Ranking orders candidates by estimated impact; it does not check reachability. Expect to discard some on review.
- **For now, use `--include`** to limit the analysis to modules you know are relevant.

## In progress

- **Extend the objective/hint** — extend the input to capture deployment and workload profile: how the system is configured and what workload/data it processes.
- **Module exclusion** — `--exclude` takes a package/module list to skip, so the engine never runs on it.
- **Exclusion agent** — infers which modules can't be reached under the given setup, workload, and configuration, and populates the exclusion list.
