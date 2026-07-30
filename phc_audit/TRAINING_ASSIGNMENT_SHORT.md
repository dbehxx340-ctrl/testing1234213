# Краткое задание исполнителю: PHC training audit

Полная спецификация: `TRAINING_EXPERIMENTS_SPEC.md`.

## Цель

Реализовать augmented quotient PHC и независимо измерить эффекты:

1. representation;
2. parameter metric;
3. fixed GN против trust-region LM;
4. kernel;
5. depth;
6. dense против matrix-free solver.

## P0 — до любого training

1. Подключить оригинальный `collective.py` commit `36946cc...` read-only.
2. Реализовать quotient layer по формулам полной спецификации.
3. Добиться:
   - augmented saddle = generic quotient = fast two-mode `<1e-10`;
   - affine reproduction `<1e-12` fp64, `<2e-6` fp32;
   - input/parameter Jacobians `<1e-6` против finite differences;
   - explicit Jacobian GN = dual update `<1e-10`;
   - augmented nodal metric = quotient nodal-equivalent metric `<1e-10`;
   - best-validation checkpoint и untouched-test protocol покрыты тестами.

## P1 — core factorial experiment

Обязательные cells:

```text
Legacy finite × fixed GN
Legacy finite × trust LM
Augmented nodal × fixed GN
Augmented nodal × trust LM
Quotient (nodal-equivalent metric) × fixed GN
Quotient (nodal-equivalent metric) × trust LM
```

После parity добавить quotient native metric.

Dataset: controlled smooth latent regression, 10 seeds, train/val/test independent. Добавить discontinuous negative control.

## P2

1. Corrected Black Cat с unseen latent + new nuisance.
2. MNIST: 50k train / 10k validation / official 10k untouched test; 5–10 seeds.
3. Depth `{1,2,4,8,16,32}` отдельно при fixed parameter и fixed compute budgets.
4. Kernel ablation TPS / r3 / Gaussian / Matérn только на победившем optimizer.

## P3

HIGGS/Epsilon pilots, затем full runs только после прохождения kill criteria. Matrix-free `Jv/J^Tv` сначала сравнить с dense fp64 reference.

## Обязательный trust LM

```text
rho = (loss_old-loss_trial)/(loss_old-loss_predicted)
rho < 0.10: reject, alpha *= 4
rho > 0.75: accept, alpha /= 2
иначе: accept
```

Максимум 5 retries, полный rollback parameters и caches, никаких coordinate-wise clipping.

## Protocol

- test не вызывается до восстановления best validation checkpoint;
- последний batch не отбрасывается;
- все seeds/configs/hashes/versions логируются;
- raw JSONL/CSV обязателен;
- одинаковый tuning budget;
- wall-clock, VRAM, solve iterations, rejected steps обязательны;
- отчёт показывает все seeds и 95% CI.

## Главные kill criteria

- quotient без численного/training выигрыша: оставить как canonical math, снять performance claim;
- trust LM без лучшего time-to-target/stability: снять practical superiority;
- TPS без выигрыша над Gaussian/Matérn: не приписывать результат уникальному kernel;
- shallow equal-budget не хуже: depth — feasibility, не necessity;
- matrix-free медленнее dense: заявлять только memory advantage.

## Deliverables

Git repo, tests/CI, configs, raw logs, split hashes, best checkpoints, aggregation script и один автоматически построенный отчёт.
