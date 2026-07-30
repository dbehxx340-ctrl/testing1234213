# PHC: дополнительные теоретико-исполняемые проверки

Использован неизменённый `collective.py` commit
`36946cc01496e8ae5264bec20dc90d3f123b0842`.

Файлы:

- `phc_theory_checks.py` — дополнительные проверки T1–T10;
- `theory_results.json` — полный результат;
- `theory_run.log` — лог;
- `test_phc_audit.py` — 15 regression tests, все прошли.

Этот отчёт отделяет точные свойства кода от свойств предлагаемой quotient-модификации.

---

# T1. `Obuchenie` в точности реализует damped Gauss–Newton

Построена реальная модель `Collective([2,2,1])`, её nodal values сделаны ненулевыми, чтобы Jacobian проходил через оба слоя. Полный Jacobian собран двумя способами:

1. аналитически из cardinal `H` и reverse sensitivities `G`;
2. central finite differences по всем 15 nodal parameters.

Получено:

```text
Jacobian vs finite differences: 3.95e-8
update from Obuchenie vs explicit GN: 6.00e-16
max absolute update difference: 1.11e-16
```

Explicit reference:

\[
\Delta Y
=
J^\top(JJ^\top+\alpha I)^{-1}r.
\]

**[ЧИСЛЕННО ПРОВЕРЕНО НА ОРИГИНАЛЬНОМ КОДЕ]** После учёта sign/absolute change of basis `Obuchenie` даёт стандартный batch-local damped-GN update в Euclidean metric nodal parameters.

Следовательно, прежняя интерпретация как L1/sign optimizer окончательно исключена.

---

# T2. Первый batch обучает только последний пакет

Опубликованный constructor задаёт последнему scalar package:

```python
rez = torch.zeros(outs, n, 1)
```

поэтому изначально

\[
K_{\mathrm{final}}^{-1}Y_{\mathrm{final}}=0.
\]

Для `Collective([3,3,3,1])` измерены нормы updates:

```text
initial final coefficient norm: 0
first batch:  [0, 0, 0.116434]
second batch: [0.011796, 0.012050, 0.092981]
```

**[АЛГЕБРАИЧЕСКИ И ЧИСЛЕННО ПРОВЕРЕНО]** На первом batch reverse sensitivity через нулевой последний пакет равна нулю, поэтому все более ранние packages получают нулевой update. После первого обновления final coefficients становятся ненулевыми, и второй batch уже достигает ранних слоёв.

Это означает, что опубликованный PHC стартует как staged procedure:

1. первый batch — обучение только output package;
2. последующие batches — постепенное включение trunk.

Это не ошибка, но важная часть optimization dynamics, не отражённая в теоретическом описании как одновременное обновление всех слоёв с самого начала.

---

# T3. `Inaccuracy` — правильная производная, кроме области clamp

Вдали от узлов:

```text
relative derivative error: 1.07e-8
max absolute error: 2.74e-9
```

То есть формула `Inaccuracy` согласуется с finite differences.

Но forward заменяет

```python
md[md < 1e-10] = 1e-10
```

на константу. Внутри области

\[
\|x-c_i\|^2<10^{-10}
\quad\Leftrightarrow\quad
\|x-c_i\|<10^{-5}
\]

настоящая производная clamped forward по соответствующему kernel term равна нулю. `Inaccuracy` продолжает дифференцировать аналитическую unclamped формулу.

Измерение для изолированного center coefficient:

```text
distance = 1e-6, squared distance = 1e-12
Inaccuracy derivative = -3.20e-5
finite-difference derivative = 0
```

Снаружи clamp, при distance `2e-5`:

```text
analytic  = -6.127911e-4
finite-difference = -6.127721e-4
```

**[ЧИСЛЕННО ПРОВЕРЕНО]** В малой окрестности каждого узла кодовый `Inaccuracy` не является точным Jacobian фактически вычисляемого clamped forward.

Практическая область мала, но это формальное нарушение Gauss–Newton correspondence на samples, попадающих ближе `1e-5` к center. Исправление — либо smooth regularization ядра, либо явное зануление derivative для clamped entries.

---

# T4. Полный finite-`(b,c)` spectrum и SPD conditions

Проверены аналитические eigenvalues:

\[
\lambda_{\mathrm{odd}}=4(b-\log2),
\qquad \text{кратность }n,
\]

\[
\lambda_{\mathrm{contrast}}=2\log2,
\qquad \text{кратность }n-1,
\]

и eigenvalues блока

\[
B=
\begin{bmatrix}
c & \sqrt{2n}(c-b)\\
\sqrt{2n}(c-b)&2nc-4nb+2(n+1)\log2
\end{bmatrix}.
\]

Максимальная ошибка полного spectrum составила `4.5e-13`–`1.5e-11`.

Условия SPD:

\[
b>\log2,
\qquad
c>\frac{nb^2}{(n+1)\log2}.
\]

Численные проверки:

| n | b | c | predicted | min eigenvalue | negative modes |
|---:|---:|---:|---|---:|---:|
| 3 | 5 | 400 | SPD | 0.753 | 0 |
| 10 | 5 | 400 | SPD | 0.682 | 0 |
| 30 | 10 | 1000 | SPD | 0.618 | 0 |
| 30 | 30 | 1000 | indefinite | -0.192 | 1 |
| 10 | 0.5 | 400 | indefinite | -0.773 | 10 |

**[АЛГЕБРАИЧЕСКИ И ЧИСЛЕННО ПРОВЕРЕНО]** Текущие `b=5,c=400` находятся в SPD region, но произвольные practical-looking `b,c` не гарантируют SPD.

---

# T5. Augmented interpolant полностью независим от `b,c`, включая off-node forward

Для произвольной constellation в `R^3`, а не только гипероктаэдра, сравнены augmented systems с

\[
K_{b,c}=K_0-bD+c\mathbf1\mathbf1^\top.
\]

При constraints

\[
\mathbf1^\top\lambda=0,
\qquad
C^\top\lambda=0
\]

имеем

\[
D\lambda=
\mathbf1\sum_j\|c_j\|^2\lambda_j,
\]

то есть gauge term попадает только в constant polynomial component. Поэтому `lambda` остаётся той же, а constant coefficient `beta` сдвигается и точно компенсирует изменение off-node kernel sum.

Результаты:

| b | c | lambda vs pure | off-node function vs pure |
|---:|---:|---:|---:|
| 5 | 400 | 1.36e-13 | 4.45e-13 |
| 10 | 1000 | 1.80e-13 | 5.86e-13 |
| 7.33054 | 1e6 | 6.07e-10 | 1.86e-9 |

**[АЛГЕБРАИЧЕСКИ ВЫВЕДЕНО И ЧИСЛЕННО ПРОВЕРЕНО]** Не только projected center matrix, но и весь augmented off-node interpolant точно независим от `b,c` в exact arithmetic. При очень большом `c` finite saddle implementation теряет несколько digits, хотя функция математически та же.

Это закрывает важное различие:

- augmented finite-`(b,c)` и pure quotient formulations функционально эквивалентны;
- legacy polynomial-free finite implementation им не эквивалентна.

---

# T6. Точная группа симметрии legacy identity layer

Для signed permutation matrix `g in B_n`:

\[
\frac{\|F(gx)-gF(x)\|}{\|gF(x)\|}
=5.79\cdot10^{-14}.
\]

Для случайной полной orthogonal rotation:

\[
\frac{\|F(Qx)-QF(x)\|}{\|QF(x)\|}
=7.68\cdot10^{-3}
\]

на выбранных probes.

**[АЛГЕБРАИЧЕСКИ ОЖИДАЕМО И ЧИСЛЕННО ПРОВЕРЕНО]** Фиксированный axis-aligned hyperoctahedron обеспечивает `B_n`-equivariance, но не произвольную `O(n)` rotation equivariance. Радиальность kernel сама по себе не расширяет symmetry group фиксированной constellation до `O(n)`.

---

# T7. `octaedrum.multi2` также корректен

`multi2` применяется к kernel rows и формирует cardinal matrix `H=M K_CC^{-1}`.

| n | fp64 structured vs dense | fp32 structured vs dense | fp32 structured vs fp64 | fp32 dense vs fp64 |
|---:|---:|---:|---:|---:|
| 125 | 1.74e-13 | 4.00e-4 | 5.89e-8 | 4.00e-4 |
| 200 | 1.08e-13 | 4.28e-4 | 5.85e-8 | 4.28e-4 |
| 784 | 1.01e-13 | 1.79e-3 | 5.72e-8 | 1.79e-3 |

**[ЧИСЛЕННО ПРОВЕРЕНО]** И `multi1`, и `multi2` являются точными structured inverse actions. В fp32 analytic structured formulas сохраняют coefficient/cardinal accuracy значительно лучше generic dense solve.

---

# T8. Native-space energy identity

Для augmented TPS solution:

\[
\lambda^\top K\lambda
=
Y^\top\lambda
\]

с относительной ошибкой

```text
2.61e-16
```

и constraint residual

```text
||P^T lambda|| = 6.15e-16.
```

Для чисто affine nodal data норма kernel coefficients:

```text
||lambda_affine|| = 1.03e-15.
```

**[АЛГЕБРАИЧЕСКИ И ЧИСЛЕННО ПРОВЕРЕНО]** Affine functions имеют нулевую quotient/native energy; nonlinear bending energy отделяется точно.

Это обосновывает отдельную affine path в quotient-native PHC, но не доказывает deep affine gauge symmetry между слоями.

---

# T9. Current damping не invariant к reparameterization

Сравнены две эквивалентные parameterizations

\[
\theta=S\varphi,
\qquad S=\operatorname{diag}(0.1,\ldots,10).
\]

При Euclidean damping `alpha=0.8` predicted output corrections различаются на

```text
19.1%.
```

При `alpha=0` различие падает до

```text
3.82e-14.
```

**[АЛГЕБРАИЧЕСКИ ОЖИДАЕМО И ЧИСЛЕННО ПРОВЕРЕНО]** Текущий `M=I` damped GN зависит от выбора nodal coordinates и не является Natural Gradient или reparameterization-invariant method.

Следовательно, переход от legacy nodal parameters к quotient coordinates при том же scalar `alpha` изменит optimizer даже при совпадающем function class. Для честной архитектурной абляции metric/damping нужно контролировать отдельно.

---

# T10. Scale covariance выполняется только modulo polynomial gauge

Для TPS

\[
\phi(sr)=s^2\phi(r)+s^2r^2\log s.
\]

Raw kernel matrix существенно отличается от homogeneous scaling:

| scale | raw relative difference | quotient-projected error |
|---:|---:|---:|
| 0.1 | 2.210 | 2.53e-15 |
| 0.5 | 0.665 | 8.40e-16 |
| 2 | 0.665 | 1.92e-15 |
| 10 | 2.210 | 3.06e-15 |

После projection на nullspace affine polynomials:

\[
Q^\top K(sC)Q=s^2Q^\top K(C)Q
\]

до fp64 noise.

**[АЛГЕБРАИЧЕСКИ И ЧИСЛЕННО ПРОВЕРЕНО]** Exact scale covariance является intrinsic/quotient property, а не equality обычных covariance matrices. Это согласуется с невозможностью нетривиального proper stationary finite-variance GP при точном scale postulate.

---

# Сводный новый вердикт

## Что дополнительно установлено

1. `Obuchenie` совпадает с explicit damped GN до machine precision.
2. На первом batch обучается только последний package; синхронное глубокое обновление начинается со второго batch.
3. `Inaccuracy` корректен вне clamp, но не является Jacobian clamped forward внутри радиуса `1e-5` от centers.
4. Полный finite spectrum и SPD conditions подтверждены.
5. Augmented interpolant полностью, включая off-node values, независим от `b,c`.
6. Точная symmetry group фиксированного legacy identity layer — `B_n`, не `O(n)`.
7. Обе structured inverse actions (`multi1`, `multi2`) корректны и численно сильны.
8. Native energy и affine nullspace работают точно в augmented formulation.
9. Scalar Euclidean damping зависит от parameterization; quotient conversion меняет optimizer metric.
10. TPS scale law точен только modulo affine polynomial gauge.

## Наиболее важные новые последствия

### Для статьи об optimizer

Код действительно реализует заявленный damped GN, но с двумя оговорками:

- первый batch не является layer-global из-за нулевого final package;
- около centers derivative не согласован с clamped forward.

### Для quotient PHC

Функциональная эквивалентность augmented finite и pure quotient formulations теперь установлена off-node, а не только на projected matrix. Но optimizer equivalence не следует, поскольку Euclidean damping зависит от coordinates.

Правильный factorial experiment должен разделять:

1. function representation;
2. parameter coordinates;
3. damping metric;
4. globalization/trust region.

### Для claims о rotation invariance

Текущий hyperoct PHC точно equivariant только к signed permutations. Полная rotation robustness может возникать статистически или после data alignment, но не следует из фиксированной constellation.

---

# Что остаётся недоступным чисто теоретико-локальному аудиту

- benchmark generalization и superiority;
- convergence после многих nonlinear updates;
- feature learning versus lazy regime;
- calibration и uncertainty;
- matrix-free speedup на реальных размерах;
- necessity of depth;
- universality;
- поведение на real datasets и distribution shift.

Эти вопросы требуют полноценных controlled training experiments, а не новых локальных identity tests.
