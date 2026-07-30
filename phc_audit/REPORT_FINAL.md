# Исполняемый аудит PHC: итоговый отчёт

Дата запуска: 2026-07-30  
Upstream: `xolod7/polyharmonic-cascade`  
Commit: `36946cc01496e8ae5264bec20dc90d3f123b0842`  
Импортирован без изменений: `/home/user/phc/repo/collective.py`  
Среда: Python 3.13.14, PyTorch 2.13.0+cpu, NumPy 2.3.5, CPU, fp64 по умолчанию в аудите.

## Артефакты

- `phc_audit_final.py` — полный исполняемый аудит;
- `test_phc_audit.py` — 9 быстрых regression tests;
- `results_final.json` — полные численные результаты;
- `run_final.log` — полный stdout основного запуска;
- `test_final.log` — результат unit tests.

Запуск:

```bash
python phc_audit_final.py --repo /home/user/phc/repo
python -m unittest -v test_phc_audit.py
```

Все 9 unit tests прошли.

---

# 1. Legacy identity

Тест использует настоящий `ApproxLayer.CalcIgnis` и реальное правило выбора ветки:

```python
invmode = 2*n + 1 > 250
```

Probes имеют фиксированную норму и направления `axis`, `diagonal`, `sparse2`, `sparse_sqrtn`, `sphere`.

## Результат

**[ЧИСЛЕННО ПРОВЕРЕНО]** `Y=C` не задаёт global identity в legacy finite-`(b,c)` слое.

Примеры median relative error:

| n | radius | axis | diagonal | sphere | branch |
|---:|---:|---:|---:|---:|---|
| 5 | 0.5 | 3.49% | 2.15% | 2.46% | dense |
| 30 | 0.5 | 3.49% | 1.94% | 2.01% | dense |
| 200 | 0.5 | 3.49% | 1.90% | 1.91% | structured |
| 5 | 1.0 | ~9.6e-11 | 3.15% | 2.65% | dense |
| 200 | 1.0 | ~9.6e-11 | 3.55% | 3.53% | structured |
| 5 | 2.0 | 12.60% | 13.94% | 13.64% | dense |
| 200 | 2.0 | 12.60% | 14.19% | 14.18% | structured |

Axis point при radius 1 является узлом. Ошибка порядка `1e-10`, а не fp64 machine epsilon, возникает из-за опубликованного off-node clamp `m=1e-10` перед `m log m`.

**Вывод:** при фиксированной геометрии probes ошибка зависит главным образом от радиуса и направления и не показывает роста с `n` на проверенных `n={5,30,200}`. Прежний рост при iid coordinate scale был следствием роста типичной нормы `||x||~sqrt(n)`, а не законом `sqrt(kappa(K))`.

Этот тест не определяет динамику композиции из 500 слоёв.

---

# 2. Structured finite-`(b,c)` inverse

Сравнивались:

- оригинальный `octaedrum.multi1`;
- `torch.linalg.solve(K,Y)`;
- fp64 reference;
- fp32 structured и dense paths.

## fp64

| n | structured coefficient vs dense solve | structured residual |
|---:|---:|---:|
| 125 | 1.12e-13 | 1.23e-12 |
| 200 | 1.57e-13 | 1.56e-12 |
| 400 | 9.24e-14 | 4.08e-12 |
| 784 | 6.47e-14 | 5.09e-12 |

**[ЧИСЛЕННО ПРОВЕРЕНО]** Structured inverse эквивалентен dense solve в fp64 до ожидаемого numerical noise.

## fp32

| n | structured coefficients vs fp64 | dense coefficients vs fp64 | structured forward vs fp64 | dense forward vs fp64 |
|---:|---:|---:|---:|---:|
| 125 | 6.25e-8 | 2.62e-4 | 3.00e-4 | 3.48e-4 |
| 200 | 6.21e-8 | 2.68e-4 | 1.83e-4 | 2.77e-4 |
| 400 | 6.09e-8 | 4.43e-4 | 2.35e-4 | 5.42e-4 |
| 784 | 6.07e-8 | 1.08e-3 | 9.60e-5 | 4.49e-4 |

Новый важный результат:

> **[ЧИСЛЕННО ПРОВЕРЕНО]** Аналитический structured inverse значительно точнее generic fp32 dense solve в coefficient space.

Однако forward error остаётся порядка `1e-4` из-за применения большой finite-`(b,c)` cardinal representation и cancellation. Поэтому structured inverse уже хорошо решает проблему coefficient inversion, но не устраняет всю finite-gauge чувствительность forward pipeline.

Однократные CPU timings сохранены в JSON, но не интерпретируются как benchmark.

---

# 3. Настоящий tangent Gramian

Ранее ошибочные тесты использовали raw kernel matrix вместо cardinal `H` и общий fake `G`. Итоговый код использует непосредственно:

- `ApproxLayer.Portion()`;
- `ApproxLayer.Neurocorrelate()`;
- reverse `ApproxLayer.Inaccuracy()`.

Модель теста:

- square identity-initialized legacy stack;
- synthetic Gaussian batch;
- внешний фиксированный scalar readout `f(x_q)=a^T x_q`;
- состояние до обучения.

## Finite-difference validation

Для `n=2`, `q=2`, batch 4 и 20 nodal parameters:

```text
relative error between sum(Omega_l) and J_fd J_fd^T = 1.80e-8
max absolute error = 3.28e-8
```

**[ЧИСЛЕННО ПРОВЕРЕНО]** Вычисляемые `Omega_l` действительно являются contributions параметрического Jacobian выбранной модели.

## Collinearity

| n | q | min alignment | mean alignment | error `W≈q Omega_1` |
|---:|---:|---:|---:|---:|
| 3 | 3 | 0.9799 | 0.9899 | 13.8% |
| 3 | 20 | 0.7153 | 0.9390 | 37.5% |
| 10 | 3 | 0.9912 | 0.9949 | 9.5% |
| 10 | 20 | 0.8923 | 0.9686 | 35.3% |
| 30 | 3 | 0.8593 | 0.9188 | 40.7% |
| 30 | 20 | 0.7475 | 0.9382 | 17.2% |

**[ЧИСЛЕННО ПРОВЕРЕНО В ЭТОЙ SYNTHETIC MODEL]** Простое `W=q Omega_1` не является точным законом; ошибки и alignment немонотонны по `n,q`.

Это не universal result для обученного PHC. В частности, опубликованный последний scalar package инициализируется иначе, а после updates меняются и forward states, и sensitivities.

## Eigenmode-aware damping probe

Для каждого `(n,q)` выбрано `alpha_1` как median positive eigenvalue `Omega_1`. Затем численно найдено `alpha*`, минимизирующее различие residual filters

```text
alpha (W+alpha I)^-1
```

и baseline filter одной `Omega_1`.

Найдено:

- `alpha*/(q alpha_1)` от 0.736 до 1.080;
- минимальная filter mismatch от 5.3% до 22.9%.

Это показывает, что Frobenius scaling `gamma*/q` нельзя непосредственно объявлять правильным damping multiplier. Даже лучший scalar `alpha` не устраняет различие eigenmodes.

**[ГИПОТЕЗА]** Training-time damping следует выбирать по спектру реального `W` и trust-region gain ratio. Текущий тест не определяет универсальный schedule.

---

# 4. Настоящий O(n*p) two-mode center solver

Реализована full-projector формула без dense `Q`, `K`, SVD, QR или eigendecomposition.

Для `Y` на узлах `[0,-I,+I]`:

```text
Pi_P Y = 1 (1^T Y)/(2n+1) + C (C^T Y)/2
Y_r    = r (r^T Y)
Y_c    = Y - Pi_P Y - Y_r
Z      = Y_c/lambda_c + Y_r/lambda_r
A      = (P^T P)^-1 P^T (Y-KZ)
```

`KZ` применяется через четыре distance classes за `O(n*p)`.

## Parity с dense augmented saddle

Проверены:

- `r^2 log r`;
- `r^3`;
- Gaussian;
- near-singular Gaussian с lengthscale 20;
- Matérn-3/2;
- inverse multiquadric;
- `n={5,10,30}`.

Для обычных kernels:

- node reproduction: `1e-16`–`2e-15`;
- off-node parity: `1e-16`–`1e-13`.

Для near-singular Gaussian:

- `lambda_c≈2.49e-5`;
- `lambda_r≈6.5e-6`–`7.9e-6`;
- node/off-node errors деградируют до порядка `1e-11`.

Constant kernel правильно отклоняется, поскольку обе quotient eigenvalues равны нулю.

**[АЛГЕБРАИЧЕСКИ И ЧИСЛЕННО ПРОВЕРЕНО]** Для nondegenerate radial center operator two-mode quotient solve имеет явную `O(n*p)` реализацию.

Ограничения:

1. `O(n*p)` относится к center solve. Off-node forward для batch `B` стоит как минимум `O(B*n*p)`.
2. Двухмодовая структура не гарантирует positivity или CPD.
3. Polynomial augmentation зависит от kernel. Для Gaussian/Matérn affine constraints являются design choice, а не обязательным nullspace.
4. Малые абсолютные eigenvalues приводят к cancellation даже при умеренном quotient condition number.

---

# 5. `sign/abs` и Gauss–Newton

Прямое численное сравнение случайного Jacobian подтверждает:

```text
relative delta error = 0.0
```

**[АЛГЕБРАИЧЕСКИ И ЧИСЛЕННО ПРОВЕРЕНО]** Published sign/absolute transformation является диагональной заменой базиса в observation space и даёт тот же dual damped-GN update для независимого scalar output.

Это не отдельный L1/IRLS optimizer.

---

# 6. Dtype bug опубликованного кода

При стандартном PyTorch default dtype `float32`:

```text
input dtype                    = float64
ApproxLayer.Preparation dtype  = float64
PreparationPars buffer dtype   = float32
```

После silent downcast следующий mixed-dtype matmul в PyTorch 2.13 завершается:

```text
RuntimeError: expected scalar type Float but found Double
```

**[ЧИСЛЕННО ПРОВЕРЕНО НА ОРИГИНАЛЬНОМ КОДЕ]** `type="double"` не поддерживает сквозную double semantics. В текущей среде training path не просто теряет точность, а может аварийно завершиться.

Исправление:

```python
result = tx.new_zeros(...)
```

нужно внести как минимум в:

- `PreparationPars`;
- `CalcPurePars`;
- `FlammaPars`.

---

# 7. Итоговый технический вердикт

## Установлено

1. Legacy `Y=C` — nodal identity, но не global identity.
2. Ошибка identity при фиксированной геометрии probes не растёт с `n` на проверенном диапазоне.
3. Опубликованный structured finite solver корректен и существенно устойчивее generic fp32 dense solve в coefficient space.
4. Finite-`(b,c)` forward всё равно сохраняет fp32 cancellation порядка `1e-4`.
5. Правильный tangent Gramian требует cardinal `H` и полноценный reverse `G`; `W=q Omega` не является общим законом.
6. Two-mode quotient center solve действительно можно реализовать за `O(n*p)` без dense algebra.
7. Kernel-agnostic относится к representation structure, но не к CPD/positivity/statistical equivalence kernels.
8. `sign/abs` не меняет damped-GN update.
9. Опубликованный double mode содержит воспроизводимый dtype defect.

## Не установлено

- training superiority quotient PHC;
- fp16 end-to-end stability;
- HIGGS speedup;
- universal damping schedule;
- поведение `Omega_l` после реальных updates;
- необходимость глубины;
- calibrated uncertainty;
- преимущество PHC над современными baselines.

## Следующий decisive experiment

Реализовать quotient-native `ApproxLayer` с:

- exact affine path;
- fast radial/contrast center solve;
- корректным off-node polynomial correction;
- dtype-safe buffers;

и провести factorial comparison:

```text
legacy finite PHC / quotient PHC
x
fixed-alpha GN / trust-region GN
```

на одинаковых seeds, batches, parameter counts и untouched test protocol.
