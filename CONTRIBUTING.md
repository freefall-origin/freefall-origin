# Contributing to FreeFall Origin

We want falsification, replication, and clear theory as much as new features.

## Good first contributions (about one hour)

1. **Replicate a result:** run E1–E3 on your machine, report Python/OS/CPU and any deviation from `docs/RESULTS.md`.
2. **Add a baseline:** implement a fair sparse logistic, HDC, Hopfield, or reservoir baseline in `experiments/`, with a fixed seed and a short protocol note.
3. **Check a derivation:** review `docs/MATHEMATICS.md` for errors in the gate/BCE relationship or complexity counts.
4. **Improve a test:** make `tests/test_smoke.py` catch a failure mode that is currently untested.
5. **Document a known limitation:** add a reproduction if you find a case where the gate fails.

## Scientific contribution rules

- State whether a claim is: established fact, supported interpretation, hypothesis, derivation, proposed experiment, measured result, or unverified claim.
- Never report a number that was not produced by code in this repository or a cited source.
- Include commands, seeds, environment, and raw result files (or a link) for every empirical claim.
- Report negative results. Do not tune on the reported test seeds.
- Use issue templates for replication reports and mechanism proposals.
- Do not add external datasets unless their license allows redistribution or the download is scripted from an official source with license noted.

## Development workflow

1. Open an issue describing the problem or question (small fixes can go straight to a PR).
2. Create a branch and keep changes focused.
3. Run `python tests/run_tests.py` and any affected experiment.
4. Update docs/results if behavior changes; do not silently overwrite prior results—add a new versioned result and log the change.
5. In the PR, list what was measured, what failed, and what remains uncertain.

## Code style

- Python 3.10+, NumPy arrays, type hints where practical.
- Keep experiment scripts deterministic given seeds.
- No secrets or personal paths in committed files.
- Avoid adding heavy dependencies unless the scientific need is clear.

## Review and disagreement

Reviewers are asked to challenge claims, not just code style. If a disagreement cannot be resolved by evidence, record it in an issue labeled `open-question` and avoid presenting either side as settled.
