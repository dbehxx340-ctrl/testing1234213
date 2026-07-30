# Техническое задание: следующий этап PHC — quotient implementation и training audit

## 0. Цель

Нужно ответить не на вопрос «можно ли обучить ещё один PHC», а на четыре разделённых вопроса:

1. **Representation:** улучшает ли augmented quotient formulation численную и функциональную корректность относительно legacy finite-`(b,c)`?
2. **Metric/coordinates:** какая часть эффекта вызвана переходом от nodal `Y` к quotient coordinates `(A,Z)`?
3. **Optimizer:** даёт ли trust-region LM преимущество над текущим fixed-`alpha` batch GN?
4. **Architecture:** нужны ли kernel, глубина и hyperoctahedron после выравнивания optimizer, parameter count и compute?

Главный запрет: не менять representation, metric, optimizer, depth и kernel одновременно. Каждый вывод должен следовать из факторного сравнения.

---

# 1. Исходный код и воспроизводимость

## 1.1. Baseline

Использовать неизменённый upstream:

```text
https://github.com/xolod7/polyharmonic-cascade
commit 36946cc01496e8ae5264bec20dc90d3f123b0842
```

`collective.py` должен находиться в `third_party/upstream_phc/` и импортироваться read-only. Legacy baseline нельзя переписывать «эквивалентно» до прохождения parity tests.

Создать отдельный adapter, который исправляет только protocol defects:

- dtype-safe buffers;
- последний incomplete batch не отбрасывается;
- validation и test разделены;
- best checkpoint выбирается по validation;
- параметры `b,c` передаются через config;
- seed и config сохраняются.

Не менять математику legacy forward и update в основном baseline.

## 1.2. Обязательная metadata

Каждый run сохраняет:

```json
{
  "git_commit": "...",
  "upstream_commit": "36946...",
  "dataset_hashes": {},
  "split_indices_hash": "...",
  "python": "...",
  "torch": "...",
  "cuda": "...",
  "gpu": "...",
  "seed": 0,
  "config": {},
  "start_time": "...",
  "wall_seconds": 0,
  "peak_vram_bytes": 0
}
```

Никаких notebook-only результатов. Каждый эксперимент запускается одной CLI-командой и пишет JSONL/CSV.

---

# 2. Структура проекта

```text
phc_train_audit/
  third_party/upstream_phc/       # pinned commit, read-only
  src/
    legacy_adapter.py
    quotient_layer.py
    quotient_cascade.py
    kernels.py
    geometry.py
    jacobian.py
    metrics.py
    checkpoint.py
    optim/
      fixed_gn.py
      trust_lm.py
      matrix_free.py
    data/
      synthetic.py
      mnist.py
      higgs.py
      epsilon.py
  tests/
    test_upstream_parity.py
    test_quotient_forward.py
    test_derivatives.py
    test_gn_update.py
    test_metric_equivalence.py
    test_checkpoint_protocol.py
  configs/
    p0_unit/
    p1_synthetic/
    p2_mnist/
    p3_higgs_epsilon/
  run.py
  aggregate.py
  README.md
```

---

# 3. Quotient-native layer: точная спецификация

Пусть centers `C` имеют форму `(N,d)` и

\[
P=[\mathbf1,C]\in\mathbb R^{N\times(d+1)},
\qquad
Q^TQ=I,
\qquad
Q^TP=0.
\]

Параметризовать nodal values как

\[
Y=PA+QZ,
\]

где

\[
A\in\mathbb R^{(d+1)\times m},
\qquad
Z\in\mathbb R^{(N-d-1)\times m}.
\]

Для

\[
K_Q=Q^TKQ
\]

имеем

\[
\mu=K_Q^{-1}Z,
\]

\[
\beta
=A-(P^TP)^{-1}P^TKQ\mu.
\]

Off-node forward:

\[
F(x)=p(x)^TA+
\left[
 k(x,C)Q-p(x)^T(P^TP)^{-1}P^TKQ
\right]K_Q^{-1}Z.
\]

Определить

\[
H_A(x)=p(x)^T,
\]

\[
H_Z(x)=
\left[
 k(x,C)Q-p(x)^T(P^TP)^{-1}P^TKQ
\right]K_Q^{-1}.
\]

Тогда

\[
F(x)=H_A(x)A+H_Z(x)Z.
\]

Для hyperoctahedron использовать explicit radial/contrast projectors и `O(d*m)` center solve из `phc_audit_final.py`; не материализовывать dense `Q` в production path. Dense saddle остаётся fp64 reference.

## 3.1. Initialization

Для square layer `d=m`:

\[
A=
\begin{bmatrix}
0\\I_d
\end{bmatrix},
\qquad
Z=0.
\]

Требование:

\[
F(x)=x
\]

до fp64/fp32 roundoff на произвольных probes.

Для non-square layer определить initialization явно и одинаково для всех сравниваемых representations.

---

# 4. Метрики parameter space — обязательная факторизация

Переход к `(A,Z)` сам меняет damped optimizer. Поэтому реализовать минимум три metrics.

## M0. Legacy/augmented nodal Euclidean metric

\[
\|\Delta Y\|^2.
\]

## M1. Nodal-equivalent metric в `(A,Z)`

Пусть

\[
T=[P,Q],\qquad Y=T\theta,
\qquad \theta=(A,Z).
\]

Чтобы

\[
\|\Delta Y\|^2
=
\Delta\theta^TM\Delta\theta,
\]

нужно

\[
M=T^TT
=
\operatorname{diag}(P^TP,I)
\]

при orthonormal `Q`.

Это mandatory control: augmented-nodal `Y` и quotient `(A,Z)` с metric M1 должны давать один и тот же linearized update и один и тот же trial function до fp64 noise.

## M2. Quotient/native metric

Для nonlinear component:

\[
\|V\|_\mathcal H^2
=Z^TK_Q^{-1}Z.
\]

Поэтому candidate step metric:

\[
M_Z=K_Q^{-1}.
\]

Affine block не имеет native bending energy, поэтому требуется отдельный положительно определённый metric:

\[
M_A=\eta_A P^TP
\]

или явно документированный alternative. Нельзя ставить нулевую regularization и затем использовать inverse.

M2 является новой гипотезой и сравнивается с M1, а не заменяет её без абляции.

---

# 5. Общий dual GN/LM solver

Решать

\[
\min_\Delta
\frac12\|r-J\Delta\|^2
+
\frac\alpha2\Delta^TM\Delta.
\]

Определить

\[
W_M=JM^{-1}J^T.
\]

Тогда

\[
q=(W_M+\alpha I)^{-1}r,
\]

\[
\Delta=M^{-1}J^Tq.
\]

Для layer blocks `(A,Z)`:

\[
\Omega_\ell=
\left(
H_A M_A^{-1}H_A^T+
H_Z M_Z^{-1}H_Z^T
\right)
\circ
(GG^T).
\]

Updates:

\[
\Delta A=M_A^{-1}H_A^T\operatorname{diag}(q)G,
\]

\[
\Delta Z=M_Z^{-1}H_Z^T\operatorname{diag}(q)G.
\]

В новой реализации использовать обычный residual `r=target-prediction`. Не переносить `sign/abs` trick без необходимости; он алгебраически эквивалентен, но усложняет аудит.

---

# 6. Trust-region LM

Data objective:

\[
L(\theta)=\frac12\|r(\theta)\|^2.
\]

Linear model:

\[
m(\Delta)=\frac12\|r-J\Delta\|^2.
\]

Так как

\[
J\Delta=W_Mq,
\]

predicted loss вычисляется без explicit `J`:

\[
m(\Delta)=\frac12\|r-W_Mq\|^2.
\]

Trial update выполняется только во временной копии parameters. Затем:

\[
\rho=
\frac{L_{old}-L_{trial}}
{L_{old}-m(\Delta)}.
\]

Минимальная политика:

```python
if not finite(trial_loss) or rho < 0.10:
    reject()
    alpha *= 4.0
elif rho > 0.75:
    accept()
    alpha /= 2.0
else:
    accept()
```

Дополнительно:

- максимум 5 retries на batch;
- denominator `<=0` означает reject;
- Cholesky failure: symmetrize, increase `alpha`, retry;
- никакого coordinate-wise clipping после solve;
- rollback должен восстанавливать и parameters, и derived coefficients/cache;
- логировать каждый trial.

Обязательные поля batch log:

```text
epoch, batch, alpha_before, alpha_after, rho,
loss_before, predicted_loss, trial_loss,
accepted, retries, solve_status,
||delta||_M, ||Jdelta||, wall_ms
```

---

# 7. Tests, которые должны пройти до обучения

Training запрещён до прохождения всех P0 tests.

## P0.1 Upstream parity

Legacy adapter против оригинального `collective.py`:

- forward fp64: relative error `<1e-12`;
- batch update fp64: `<1e-11`;
- structured branch `n=125,200,784`.

## P0.2 Augmented/quotient parity

Для random `Y`, random probes и `n={2,5,10,30}`:

- dense augmented saddle;
- generic orthogonal quotient;
- fast radial/contrast quotient.

Требования:

```text
node reproduction < 1e-12
coefficient/function parity < 1e-10
```

Проверить TPS, `r^3`, Gaussian и Matérn. Для каждого kernel логировать `lambda_contrast`, `lambda_radial`; singular modes должны завершаться явной ошибкой.

## P0.3 Exact affine reproduction

Для random affine maps

\[
F(x)=Ax+b
\]

и fp64/fp32:

```text
fp64 relative error < 1e-12
fp32 relative error < 2e-6
```

## P0.4 Gauge invariance

Augmented forward для `(b,c)=(0,0),(5,400),(10,1000)` должен совпадать off-node:

```text
fp64 < 1e-10
```

## P0.5 Derivatives

Finite differences для:

- input Jacobian;
- `A` Jacobian;
- `Z` Jacobian;
- full cascade Jacobian;
- `W=sum Omega_l`.

Требование away from singularities/clamps:

```text
relative error < 1e-6
```

Не использовать hard clamp с производной unclamped функции.

## P0.6 GN update

Tiny cascade: explicit full Jacobian против dual structured update:

```text
relative update error < 1e-10 fp64
```

## P0.7 Metric equivalence

Augmented-nodal M0 против quotient M1:

```text
Jdelta parity < 1e-10
trial forward parity < 1e-10
```

Если тест не проходит, representation и optimizer перепутаны.

## P0.8 Checkpoint/protocol

Автоматический тест должен подтвердить:

- best validation epoch реально восстанавливается;
- test evaluator не вызывается до конца run;
- incomplete batch обрабатывается;
- resume даёт тот же следующий update;
- seeds воспроизводят run.

---

# 8. Факторная матрица core experiments

## 8.1 Representation × optimizer

Минимум шесть обязательных cells:

| ID | Representation | Coordinates/metric | Optimizer |
|---|---|---|---|
| L-F | legacy finite polynomial-free | nodal M0 | fixed-alpha GN |
| L-T | legacy finite polynomial-free | nodal M0 | trust-region LM |
| A-F | augmented CPD | nodal Y, M0 | fixed-alpha GN |
| A-T | augmented CPD | nodal Y, M0 | trust-region LM |
| Q1-F | quotient `(A,Z)` | nodal-equivalent M1 | fixed-alpha GN |
| Q1-T | quotient `(A,Z)` | nodal-equivalent M1 | trust-region LM |

После parity A↔Q1 добавить:

| ID | Representation | Metric | Optimizer |
|---|---|---|---|
| Q2-F | quotient | native candidate M2 | fixed-alpha GN |
| Q2-T | quotient | native candidate M2 | trust-region LM |

## 8.2 Adam controls

Только после core GN matrix:

- legacy nodal + Adam;
- quotient `(A,Z)` + Adam.

Одинаковые initial functions, parameter counts, batches и tuning budget. Adam нужен для ответа «kernel или solver», а не как основной optimizer.

## 8.3 Kernel factor

Только на победившей quotient/optimizer configuration:

- TPS `r^2 log r`;
- `r^3`;
- Gaussian;
- Matérn-3/2.

Перед training проверять mode eigenvalues и нормировать absolute kernel scale, иначе `alpha` несопоставим.

---

# 9. Единый tuning protocol

Чтобы absolute kernel scale и depth не превращали `alpha` в несопоставимое магическое число, основной search задаётся через initial tangent spectrum.

Пусть `lambda_med` — median strictly-positive eigenvalue `W_0` на фиксированном calibration batch.

## Fixed GN

```text
tau in {0.03, 0.1, 0.3, 1, 3, 10}
alpha = tau * lambda_med
```

Для reproduction paper дополнительно запустить author-specified absolute `alpha`, но не смешивать его с основным normalized search.

## Trust LM

```text
initial tau in {0.3, 1, 3}
alpha_0 = tau * lambda_med
increase factor = 4
decrease factor = 2
accept threshold = 0.10
decrease threshold = 0.75
max retries = 5
alpha_min = 1e-8 * lambda_med
alpha_max = 1e8 * lambda_med
```

## Adam controls

```text
learning_rate in {1e-4, 3e-4, 1e-3, 3e-3}
weight_decay in {0, 1e-5, 1e-4}
```

Adam получает не большее число trials, чем PHC optimizer cells.

## Early stopping

- primary validation metric задаётся до запуска;
- patience: 20 validation evaluations для pilots, 50 для final;
- `min_delta` задаётся в config;
- max epochs одинаков внутри одного factorial comparison;
- сохраняется именно best-validation checkpoint;
- test вызывается после окончания tuning и freeze config.

## Batch size

Внутри representation × optimizer factorial batch size должен быть одинаков. Отдельная batch-size ablation проводится позже, потому что batch size меняет и stochasticity, и размер dual solve.

---

# 10. Эксперимент S1: controlled smooth regression

## Data generator

Для каждого seed:

```python
n = 20
latent_dim = 3
Q = random orthogonal n x n
x ~ N(0, I_n)
z = x @ Q[:, :3]
y = sin(1.7*z1) + 0.5*z2**2 + 0.3*z1*z3 + 0.2*cos(2*z3) + eps
eps ~ N(0, sigma**2)
```

Splits генерируются независимо:

```text
train  = 10_000
valid  = 2_000
test   = 20_000
```

Noise:

```text
sigma in {0, 0.1, 0.3}
```

Data-efficiency subsets:

```text
250, 1_000, 5_000, 10_000 train examples
```

Варианты:

1. axis-aligned latent subspace;
2. randomly rotated subspace;
3. new rotation at test — distribution-shift negative/control test.

Baselines:

- ridge/linear;
- RBF kernel ridge после true latent projection — oracle upper reference;
- PCA+kernel ridge;
- PLS+kernel ridge;
- 2-layer MLP Adam;
- bottleneck MLP;
- все PHC core cells.

Metrics:

- RMSE;
- MAE;
- wall time to target RMSE;
- rejected LM steps;
- output/Jacobian fp32-vs-fp64 error;
- train/validation gap.

Seeds: **10**.

## Negative control

Заменить teacher на

\[
y=\operatorname{sign}(z_1)+0.5\mathbf1[z_2>0].
\]

PHC не должен объявляться универсально лучшим, если smooth inductive bias проигрывает на discontinuity.

---

# 11. Эксперимент S2: corrected Black Cat

Не использовать только исходный final RMSE, где latent grid большей частью уже виден.

Создать четыре test sets:

1. seen latent + old nuisance;
2. seen latent + new nuisance;
3. unseen latent + old nuisance;
4. unseen latent + new nuisance.

Дополнительно:

- 10 seeds;
- одинаковый clipping;
- отдельный validation;
- KionX baseline;
- PLS/PCA supervised-subspace baselines;
- bottleneck MLP;
- quotient/legacy core matrix.

Главная метрика — unseen latent + new nuisance. Остальные нужны для decomposition ошибки.

Kill criterion: если PHC не превосходит supervised projection + smooth regressor при равном compute, Black Cat не является evidence уникального PHC inductive bias.

---

# 12. Эксперимент M1: MNIST reproduction без test leakage

## Split

Из официальных 60k train:

```text
train: 50_000
validation: 10_000
```

Официальные 10k test не оцениваются до восстановления best validation checkpoint.

Split indices сохраняются и хэшируются.

## Сравнения

- точная опубликованная legacy schema;
- quotient с той же schema и числом parameters;
- fixed GN / trust LM;
- parameter-matched MLP Adam;
- compute-matched MLP Adam;
- optional Gaussian/Matérn quotient только после TPS core.

Training targets сначала оставить такими же squared `{-1,+1}`, чтобы воспроизвести статью. Logistic/softmax IRLS — отдельный последующий experiment.

Seeds: минимум 5, лучше 10.

Метрики:

- validation accuracy/loss по эпохам;
- test accuracy один раз на seed;
- mean ± std и bootstrap 95% CI;
- wall-clock, GPU hours, peak VRAM;
- parameters;
- accepted/rejected steps;
- train-to-validation generalization;
- fp32/fp64 probe discrepancy.

Никакого выбора depth/kernel/alpha по test.

---

# 13. Эксперименты H1/E1: HIGGS и Epsilon

Запускать только если S1 и M1 прошли acceptance criteria.

## HIGGS

Официальные последние 500k остаются test.

Из первых 10.5M:

```text
train: 9.5M
validation: 1.0M
```

Pilot до full run:

```text
train: 1M
validation: 100k
без обращения к official test
```

Metrics:

- ROC AUC;
- log loss;
- Brier score;
- calibration error;
- wall-clock/GPU-hours;
- time-to-AUC thresholds;
- memory.

## Epsilon

Зафиксировать OpenML data ID, version и row-order hash. Проверить соответствие официальному split.

Из 400k training rows:

```text
train: 360k
validation: 40k
```

Официальные 100k test — один final evaluation.

Baselines для tabular stage:

- CatBoost;
- LightGBM;
- RealMLP/TabM при доступной официальной реализации;
- parameter-matched MLP;
- legacy/quotient PHC.

Tuning budget должен быть одинаковым числом configurations или одинаковым compute budget.

---

# 14. Depth ablation

Не начинать с 500 слоёв.

Проверить:

```text
q in {1, 2, 4, 8, 16, 32}
```

Два разных протокола:

## D-P. Fixed parameter budget

Ширины выбираются так, чтобы total trainable scalars отличались не более чем на 5%.

## D-C. Fixed compute budget

Ограничить:

- total wall/GPU seconds;
- число `Jv/J^T v`;
- число accepted updates.

Отчёт обязан разделять эти протоколы. Нельзя одновременно объявить budget fixed по parameters и compute, если это не выполнено.

Логировать:

- layerwise update norms;
- activation norms;
- Jacobian singular-value estimates;
- `Omega_l` alignment на фиксированном probe batch;
- NTK/tangent drift на train и held-out probes.

Kill criterion: если shallow model при том же budget достигает той же validation metric, claim о необходимости глубины снимается.

---

# 15. Matrix-free этап

Только после dense fp64 reference.

Реализовать exact:

\[
J_\ell^Tv
=
H_\ell^T\operatorname{diag}(v)G_\ell,
\]

и соответствующий `Jv`.

Tests:

```text
Jv vs explicit J       < 1e-10 fp64
J^T v vs explicit J^T < 1e-10
Wv vs dense Wv         < 1e-10
CG delta vs Cholesky   < requested solve tolerance
```

Сравнить:

- dense Cholesky;
- unpreconditioned CG;
- Jacobi;
- proposed KFAC-like preconditioner;
- optional LSMR/LSQR.

Логировать:

- iterations;
- true residual, не только recursive residual;
- matvec count;
- setup time;
- solve time;
- peak memory;
- update discrepancy;
- final training metric.

Kill criterion: если matrix-free медленнее dense при доступной памяти и нужной точности, заявлять только memory advantage.

---

# 16. Statistical protocol

## Seeds

- unit tests: fixed deterministic;
- synthetic: 10 seeds;
- MNIST: 5–10;
- full HIGGS/Epsilon: минимум 3 из-за стоимости, после pilot.

## Reporting

Для каждого cell:

```text
mean, std, median, min, max, 95% CI
```

Показывать все seeds, не только лучший.

## Hyperparameter tuning

- tuning только по validation;
- одинаковый tuning budget;
- search space публикуется;
- best config выбирается автоматически;
- test вызывается один раз после freeze config.

## Multiple comparisons

Главный primary endpoint задаётся заранее. Остальные metrics secondary. Не выбирать post hoc dataset/metric, где PHC выглядит лучше.

---

# 17. Обязательные diagnostics

На fixed probe batch сохранять после initialization и после выбранных accepted updates:

1. eigenvalue quantiles `W`: min-positive, p10, p50, p90, max;
2. effective rank;
3. condition of `W+alpha I`;
4. `||Jdelta||`, `||delta||_M`;
5. linearization error:
   \[
   \frac{\|r_{trial}-(r-J\Delta)\|}{\|r\|};
   \]
6. tangent drift:
   \[
   \frac{\|W_t-W_0\|_F}{\|W_0\|_F};
   \]
7. train–held-out cross tangent kernel drift;
8. layerwise `Omega_l` norm/alignment;
9. affine versus nonlinear update energy;
10. fp32 versus fp64 output/Jacobian discrepancy.

Diagnostics не должны вычисляться на test data.

---

# 18. Kill criteria

## Quotient numerical superiority

Ослабляется, если после dtype fix на нескольких tasks:

- fp32 output/Jacobian errors не меньше legacy;
- convergence/time-to-target не лучше;
- rejection/NaN rate не ниже.

Даже отрицательный результат не отменяет mathematical canonicality quotient formulation, но снимает claim о numerical necessity.

## Trust-region

Снять claim о practical superiority, если при одинаковом target metric:

- wall-clock не лучше fixed alpha;
- rejection/retry overhead доминирует;
- stability не улучшается.

## Native metric M2

Отклонить, если M2 систематически хуже nodal-equivalent M1 после одинакового tuning budget.

## Kernel choice

Если TPS не отличается от Gaussian/Matérn после optimizer control, нельзя приписывать результат indifference-derived kernel.

## Depth

Если shallow equal-budget model не хуже, 500-layer claim остаётся feasibility demonstration, а не evidence необходимости глубины.

## Matrix-free

Если iterations превышают break-even, оставить как memory-saving method, не speed claim.

---

# 19. Приоритет и compute gates

## Gate P0 — CPU, обязательно

Все unit/parity/derivative/metric tests. Никакого training до green CI.

## Gate P1 — один GPU, часы

- S1 smooth + discontinuous control;
- core six-cell matrix;
- 3 preliminary seeds;
- MNIST 1 seed smoke test.

Proceed condition:

- quotient implementation passes all parity;
- no unexplained NaN;
- trust LM accepts большинство разумных steps;
- logging/checkpoint protocol работает.

## Gate P2 — один GPU, дни

- S1 10 seeds;
- Black Cat corrected;
- MNIST 5 seeds;
- depth `q<=32`.

## Gate P3 — дорогой

- HIGGS/Epsilon pilots;
- matrix-free at realistic batch sizes;
- full tabular baselines.

Full HIGGS 500 epochs запрещён до прохождения pilot kill criteria.

---

# 20. Итоговые deliverables исполнителя

Исполнитель должен вернуть:

1. Git repository с pinned upstream submodule/vendor hash.
2. `pytest`/`unittest` suite и CI config.
3. Все configs.
4. Raw JSONL/CSV для каждого run.
5. Split indices и hashes.
6. Checkpoints best-validation models.
7. Aggregation script, который строит таблицы из raw logs.
8. Один отчёт без ручного копирования цифр.
9. Таблицу failed/rejected hypotheses по kill criteria.
10. Инструкцию воспроизведения каждой итоговой строки одной командой.

Главный итоговый отчёт должен начинаться не с лучшей accuracy, а с factorial decomposition:

```text
representation effect
metric/coordinates effect
optimizer/globalization effect
kernel effect
depth effect
compute/memory effect
```

Только после этого допустим общий claim о практической ценности PHC.
