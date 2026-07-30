# PHC executable audit

This directory contains a reproducible CPU audit of the published PHC code at commit
`36946cc01496e8ae5264bec20dc90d3f123b0842`.

## Files

- `phc_audit_final.py` — main executable audit;
- `test_phc_audit.py` — fast regression tests;
- `REPORT_FINAL.md` — first executable-audit report in Russian;
- `phc_theory_checks.py` — additional theory/code checks T1–T10;
- `THEORY_CHECKS_REPORT.md` — report for the additional checks;
- `results_final.json`, `theory_results.json` — machine-readable outputs;
- `run_final.log`, `theory_run.log` — complete run logs;
- `test_final.log` — unit-test log (15 tests);
- `TRAINING_EXPERIMENTS_SPEC.md` — full specification for the next training stage;
- `TRAINING_ASSIGNMENT_SHORT.md` — short handoff brief for an implementer.

## Run

```bash
python phc_audit_final.py --repo /path/to/polyharmonic-cascade
python phc_theory_checks.py --repo /path/to/polyharmonic-cascade
python -m unittest -v test_phc_audit.py
```

Dependencies used for the recorded run:

```text
Python 3.13.14
PyTorch 2.13.0+cpu
NumPy 2.3.5
scikit-learn 1.6.1
```

The audit imports the original `collective.py`; it does not replace it with a synthetic implementation for the legacy-layer and tangent-Gramian tests.
