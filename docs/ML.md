ML-модуль U-Ray

Справочник по math, linalg, nn и рецептам обучения.

Содержание

1. math
2. linalg
3. nn: shape
4. nn: активации
5. nn: слои и forward
6. nn: backprop-примитивы
7. nn: high-level API
8. nn: autodiff и составляемые слои
9. nn: загрузка наборов данных
10. nn: оптимизаторы
11. nn: сохранение моделей
12. Контракт skip_last_act
13. Состояние оптимизатора и save/load
14. Численная устойчивость
15. Формат JSON
16. Рецепты

---

math

Функция Пример Результат
math.pi  3.141592653589793
math.e  2.718281828459045
math.sqrt(x) sqrt(2) 1.4142135623730951
math.exp(x) exp(0) 1.0
math.log(x) log(1) 0.0
math.abs(x) abs(-7) 7.0
math.sin(x) sin(0) 0.0
math.cos(x) cos(0) 1.0
math.rand()  случайное [0, 1)

Все math.* возвращают float.

---

linalg

Функция Что делает
dot(a, b) Скалярное произведение двух векторов
matmul(A, B) Умножение матриц
transpose(A) Транспонирование
zeros(n) Вектор из n нулей (0.0)
ones(n) Вектор из n единиц (1.0)
sum(a) Сумма элементов
max(a) Максимум
min(a) Минимум

---

nn: shape

nn.shape(x)

Возвращает форму структуры:

· nn.shape([1, 2, 3]) → [3] (вектор)
· nn.shape([[1, 2], [3, 4]]) → [2, 2] (матрица 2×2)
· nn.shape([]) → [0] (пустой список)

Для матрицы проверяет, что все строки одинаковой длины. Используется в forward/dense для явной валидации.

---

nn: активации

Функция Что делает
nn.relu(x) max(0, x)
nn.leaky_relu(x) x если x > 0, иначе 0.1 * x
nn.sigmoid(x) 1 / (1 + exp(-x)), стабильная
nn.relu_vec(v) Поэлементно для вектора
nn.leaky_relu_vec(v) Поэлементно для вектора
nn.sigmoid_vec(v) Поэлементно для вектора
nn.softmax(v) Нормирует вектор в распределение (log-sum-exp)

---

nn: слои и forward

nn.dense(in_dim, out_dim)

Создаёт слой — словарь {"W": [[...]], "b": [...]}:

· W — матрица out_dim × in_dim, веса случайные (Xavier/He)
· b — вектор длины out_dim, нули

```
layer = nn.dense(2, 4)
print(layer)  // {"W": [[...], ...], "b": [0.0, 0.0, 0.0, 0.0]}
```

nn.forward(layer, x)

Прямой проход одного слоя: W·x + b. Возвращает вектор длины out_dim.

nn.mse(yhat, y)

Среднеквадратичная ошибка по двум векторам.

nn.rbf_features(x, centers, gamma=1.0)

Гауссовы radial-basis признаки. `x` имеет форму `[D]` или `[N,D]`,
`centers` — `[K,D]`; выход имеет форму `[K]` или `[N,K]`.
Градиенты вычисляются для входа и центров, поэтому центры можно обучать
вместе с последующим dense-слоем.

nn.som_bmu(sample, codebook)
nn.som_update(codebook, sample, learning_rate, radius)
nn.gng_step(nodes, edges, errors, sample, winner_rate, neighbor_rate, max_edge_age)
nn.gng_insert(nodes, edges, errors, alpha)
nn.elm_features(inputs, hidden_weights, hidden_biases)
nn.elm_solve(features, targets, ridge)
nn.art1_step(sample, prototypes, vigilance, choice_bias=0.001)
nn.hopfield_store(patterns)
nn.hopfield_recall(state, weights, max_sweeps)
nn.hopfield_energy(state, weights)
nn.affine_coupling(values, shift, log_scale, mask)
nn.affine_coupling_inverse(values, shift, log_scale, mask)
nn.normal_log_prob(values)
nn.realnvp_coupling(values, conditioner_weights, conditioner_bias, mask, scale_limit=1.0)
nn.realnvp_coupling_inverse(values, conditioner_weights, conditioner_bias, mask, scale_limit=1.0)
nn.maf_forward(values, conditioner_weights, conditioner_bias, scale_limit=1.0)
nn.maf_inverse(values, conditioner_weights, conditioner_bias, scale_limit=1.0)
nn.glow_mix(values, invertible_matrix)
nn.glow_mix_inverse(values, invertible_matrix)
nn.glow_squeeze(image)
nn.glow_unsqueeze(values)
nn.glow_split(values, split_index)
nn.glow_merge(retained, factored)
nn.permute(values, axes)
nn.memory_read(memory, query, temperature=1.0)
nn.memory_write(memory, key, value, rate=0.1, temperature=1.0)
nn.memory_update(memory, attention, erase, add)
nn.memory_link_update(link, precedence, write_weights)
nn.memory_link_read(link, read_weights, reverse=false)
nn.memory_read_weights(content_weights, forward_weights, backward_weights, mode_weights)
nn.memory_usage_update(usage, read_weights, write_weights, free_gate=0.0)
nn.memory_allocation(usage)
nn.memory_write_weights(content_weights, allocation_weights, allocation_gate)
nn.ssm_scan(inputs, input_kernel, decay, output_kernel, initial_state=None)
nn.ssm_associative_scan(inputs, input_kernel, decay, output_kernel, initial_state=None)
nn.selective_ssm_scan(inputs, input_kernel, decay_kernel, output_kernel, initial_state=None)
nn.ssm_linear_scan(inputs, input_kernel, transition, output_kernel, initial_state=None)
nn.neural_ode_rk4(initial_state, field_kernel, field_bias, dt, steps)
nn.rotary_embedding(value, base=10000)
nn.lif_step(membrane, current, decay=0.9, threshold=1.0, surrogate_slope=1.0)
nn.stdp_step(weights, pre_trace, post_trace, pre_spikes, post_spikes, ...)
nn.actnorm_init(batch, epsilon=1e-6)
nn.actnorm_forward(values, shift, log_scale)
nn.actnorm_inverse(values, shift, log_scale)
nn.rbm_cd(visible, weights, visible_bias, hidden_bias, learning_rate, gibbs_steps, seed)
nn.rbm_cd1_meanfield(visible, weights, visible_bias, hidden_bias, learning_rate)

Примитивы Self-Organizing Map: `som_bmu` возвращает координаты ближайшего
нейрона в сетке `[H,W,D]`, а `som_update` возвращает новую codebook с
Gaussian neighborhood update. Это конкурентное обучение, не autograd-операция.

nn.pnn_predict(sample, prototypes, labels, sigma, num_classes)

Probabilistic Neural Network inference: суммирует Gaussian Parzen kernels по
классам и возвращает нормированные вероятности. Это непараметрический
классификатор с сохранёнными prototypes, не обучаемый градиентным спуском.

Growing Neural Gas примитивы работают с узлами `[N,D]`, рёбрами `[E,3]`
(`i`, `j`, `age`) и накопленными ошибками `[N]`. `gng_step` находит два
ближайших узла, адаптирует победителя и его соседей, увеличивает/обрезает
возраст рёбер и сбрасывает ребро между двумя победителями. `gng_insert`
вставляет midpoint между узлом с максимальной ошибкой и его самым ошибочным
соседом, разделяя ребро и обновляя ошибки. Планирование частоты вставки и
глобальное затухание ошибки задаются U-Ray training loop.

Extreme Learning Machine: `elm_features` применяет фиксированный tanh-hidden
слой к входам `[D]` или `[N,D]`; `elm_solve` вычисляет выходные веса
ridge-регрессией из `features [N,H]` и `targets [N,O]`. Это closed-form
обучение без backpropagation; положительный `ridge` стабилизирует решение.
Текущая реализация строит primal normal equations, поэтому для очень широкого
hidden layer лучше уменьшать `H` или использовать minibatch/dual solver.

ART1 принимает бинарный вектор и текущие category prototypes, выбирает
категорию по choice function, проверяет vigilance и сужает совпавший prototype
побитовым AND. Если резонанс не достигнут, добавляет новую категорию.
`art1_step` возвращает `[prototypes, category_index]`; это online clustering
для бинарных входов.

Hopfield associative memory принимает bipolar patterns (`-1`/`1`).
`hopfield_store` строит симметричную Hebbian-матрицу с нулевой диагональю;
`hopfield_recall` выполняет детерминированные asynchronous updates до
стабилизации или лимита sweep-ов и возвращает `[state, energy]`.
`hopfield_energy` позволяет проверить функцию Ляпунова сети.

Affine coupling для normalizing flows оставляет элементы с `mask=1` без
изменений, а для `mask=0` применяет `y=x·exp(log_scale)+shift`; возвращает
`[values, log_abs_det_jacobian]`. Forward/inverse сохраняют autograd-графы
для values, shift и log_scale. `normal_log_prob` вычисляет differentiable
log-density стандартного Gaussian base. `flow_train.ur` обучает стек affine
flows максимизацией log-likelihood и декодирует base sample.
`realnvp_coupling` принимает `[...,D]` и строит на каждой позиции
data-dependent conditioner
`tanh(masked_values · W + b)`, разделяет его выход на shift/log-scale и
обучается end-to-end; ограничение масштаба задаёт `scale_limit`.
`realnvp_train.ur` обучает conditioned stack и выполняет inverse sampling.
`maf_forward` использует causal triangular mask внутри conditioner; forward
сохраняет autograd-граф, а `maf_inverse` последовательно декодирует latent
вектор для sampling (inverse сейчас inference-only). `maf_train.ur` обучает
MAF по Gaussian log-likelihood. `glow_mix` выполняет invertible linear mixing
без внешней библиотеки и поддерживает autograd в forward; он принимает
тензоры `[...,D]` и применяет матрицу по последней оси.
`glow_squeeze`/`glow_unsqueeze` выполняют reversible rearrangement
`[H,W,C] ↔ [H/2,W/2,4C]` с autograd.
`glow_split`/`glow_merge` factor-out и восстанавливают часть последних channels
с сохранением autograd; это позволяет моделировать Gaussian prior отдельно
для retained и factored latent частей.
`permute` меняет порядок осей для произвольных tensor ranks и сохраняет
градиенты, включая channel-last/channel-first переходы.
`memory_read` выполняет softmax content addressing по матрице слотов и
возвращает read-вектор вместе с весами; `memory_write` дифференцируемо
интерполирует выбранные слоты в сторону записываемого вектора. Обе операции
сохраняют градиенты к памяти и управляющим query/key.
`lif_step` выполняет leaky integrate-and-fire update, threshold spike и soft
reset; triangular surrogate gradient протягивает градиенты через spike, а
`threshold` может быть scalar или per-neuron trainable tensor формы как
`membrane`.
`stdp_step` обновляет матрицу синапсов по pre/post traces: causal pairs
potentiate, anti-causal pairs depress; traces затухают, веса ограничиваются
заданным диапазоном. Reward в `[-1,1]` масштабирует update и при отрицательном
значении меняет направление коррекции.
`glow_mix_train.ur` показывает maximum-likelihood обучение matrix-параметров.
`actnorm_init` оценивает mean/std по batch и возвращает начальные shift и
log-scale; параметры обучаются через differentiable `actnorm_forward`.
`actnorm_train.ur` показывает likelihood training и inverse sampling.
`glow_spatial_train.ur` показывает spatial flow с одним factor-out уровнем;
`glow_multilevel_train.ur` обучает двухуровневый 4×4 Glow-like flow с
Gaussian prior на каждой factor-out части и обратной генерацией.
`glow_conv_coupling.ur` показывает двухслойный convolutional affine conditioner
(3×3 Conv2D, tanh, затем 1×1 Conv2D) с воспроизводимой инициализацией;
inverse roundtrip проверяется численно. Произвольное число
уровней, spline flows и richer base distributions пока не реализованы.
`memory_network.ur` обучает content-addressable query/read и differentiable
write на компактной матрице слотов.
`memory_temporal_links.ur` демонстрирует последовательные записи и traversal
по temporal links в обоих направлениях, затем смешивает их с content read.
`memory_allocation.ur` показывает обновление usage/free gate, выбор наименее
используемых слотов и gated write-weight mixing.
`ssm_scan.ur` обучает компактный state-space sequence model с BPTT.
`ssm_associative_scan.ur` обучает ту же модель через prefix-scan вариант.
`selective_ssm.ur` обучает input-selective state-space sequence model.
`ssm_linear_scan.ur` обучает SSM с полной transition matrix.
`neural_ode_rk4.ur` обучает параметры vector field через RK4 trajectory loss.
`rotary_embedding.ur` применяет RoPE к последовательностям query/key features.
`memory_update` также предоставляет NTM-style erase/add обновление с
дифференцируемыми attention, erase и add векторами.
`memory_link_update` обновляет temporal-link matrix и precedence vector при
записи; `memory_link_read` дифференцируемо двигает read weights вперёд
или назад по порядку записи.
`memory_read_weights` смешивает content, forward и backward addressing по
трём дифференцируемым mode weights.
`memory_usage_update` применяет NTM read/write/free-gate формулу, а
`memory_allocation` возвращает differentiable least-used-slot allocation.
`memory_write_weights` смешивает content-based и allocation-based веса через
обучаемый allocation gate.
`spiking_lif.ur` обучает двухнейронный recurrent LIF layer с trainable
input/recurrent connections и отдельными thresholds по времени.
`spiking_stdp.ur` показывает локальное trace-based STDP-обучение весов без
backpropagation.
`ssm_scan` выполняет diagonal state-space recurrence и возвращает sequence
outputs вместе с финальным состоянием; BPTT дифференцирует через время и
обучает input/state/output matrices. Это последовательный scan, не
оптимизированный parallel S4/Mamba kernel.
`ssm_associative_scan` вычисляет те же diagonal affine recurrences через
associative prefix composition; текущий pure-CPU runtime выполняет scan stages
последовательно и не получает автоматического ускорения от этой формы.
`selective_ssm_scan` использует input-conditioned sigmoid gate для каждого
state channel и также обучает recurrence через BPTT.
`ssm_linear_scan` использует полную dense transition matrix вместо diagonal
decay vector и сохраняет BPTT через все state-to-state связи.
`neural_ode_rk4` интегрирует обучаемое tanh-векторное поле фиксированным шагом
RK4 и дифференцирует через все шаги к начальному состоянию и параметрам поля.
Это reference CPU-путь без adaptive step-size или stiff solver.
`rotary_embedding` вращает пары признаков по стандартной частотной сетке RoPE
и сохраняет батчевую форму; обратный проход применяет transpose rotation.
RoPE можно включить непосредственно в self-attention и Transformer-блок, включая
causal full-sequence forward и incremental KV-cache decoding.

`rbm_cd` выполняет stochastic CD-k: Bernoulli Gibbs sampling, положительную
и отрицательную фазу, обновление весов и обоих bias. `gibbs_steps=1` задаёт
CD-1; обязательный integer `seed` обеспечивает воспроизводимость одного шага.
Возвращаются новые параметры, reconstruction probabilities и sampled visible
state. `rbm_cd1_meanfield` оставлен как отдельное детерминированное приближение,
а не как замена stochastic sampler. Пример `rbm_train.ur` показывает цикл
обучения на нескольких образцах.

nn.bce(yhat, y)

Бинарная кросс-энтропия (для вероятностей после сигмоиды). Клиппинг eps = 1e-12.

nn.categorical_cross_entropy(yhat, y)

Категориальная кросс-энтропия (для вероятностей после softmax). Клиппинг eps = 1e-12.

---

nn: backprop-примитивы

nn.forward_dense(layer, x)

Прямой проход с кэшем. Возвращает [z, x].

nn.backward_dense(layer, x, grad_z)

Градиенты одного слоя. Возвращает [grad_W, grad_b, grad_x].

nn.mse_grad(yhat, y)

Градиент MSE по yhat: 2 * (yhat - y) / len(yhat).

nn.bce_grad(yhat, y)

Градиент BCE по z (для BCE+sigmoid): (yhat - y) / len(yhat).

nn.cce_grad(yhat, y)

Градиент CCE по z (для CCE+softmax): (yhat - y) / len(yhat).

nn.sigmoid_grad(z)

sigmoid(z) * (1 - sigmoid(z)).

nn.relu_grad(z)

1.0 если z > 0, иначе 0.0.

---

nn: high-level API

nn.mlp(sizes, act, out_act)

Создаёт многослойную сеть.

· sizes — список размеров: [in, h1, h2, ..., out]
· act — активация промежуточных слоёв: "sigmoid", "relu", "leaky_relu" (по умолчанию "leaky_relu")
· out_act — активация выходного слоя: "sigmoid", "softmax", "linear" (по умолчанию "sigmoid")

Возвращает DictValue с полями "layers", "act", "out_act".

```
model = nn.mlp([2, 8, 8, 1], "leaky_relu", "sigmoid")       // бинарная классификация
model = nn.mlp([2, 16, 16, 3], "leaky_relu", "softmax")     // многоклассовая
model = nn.mlp([2, 16, 1], "leaky_relu", "linear")          // регрессия
```

Перед исполнением U-Ray статически проверяет размерности, которые можно
вывести из литералов и известных переменных. Например, если `nn.dense(2, 4)`
передаёт вектор длины 4 в `nn.dense(5, 1)`, файл завершится ошибкой проверки
до выполнения первой инструкции. Для `nn.mlp` также проверяются известные
ширины `X` и `Y` в `nn.train` и `nn.evaluate`.

```uray
import nn

first = nn.dense(2, 4)
second = nn.dense(5, 1)
hidden = nn.forward(first, [0.0, 1.0])
output = nn.forward(second, hidden) // ошибка: слой ожидает 5, получено 4
```

Для отдельной проверки без запуска программы выполни `./uray check file.ur`.
Размерности, зависящие от пользовательского ввода или динамических вычислений,
остаются под runtime-проверками.

nn.forward_mlp(model, x)

Прямой проход всей сети. Возвращает cache:

```
cache = [x, z1, h1, z2, h2, ..., zN, out]
```

где x — вход, z_k — выход слоя k до активации, h_k — после, out — финальный выход.

nn.backward_mlp(model, cache, grad_out, skip_last_act)

Обратный проход. Возвращает grads — список [grad_W, grad_b] по слоям, в порядке от первого к последнему.

skip_last_act (по умолчанию false) — контракт (см. ниже).

nn.accuracy(yhat, y)

Доля правильных предсказаний (порог 0.5) для бинарной классификации.

nn.summary(model)

Печатает архитектуру: act, out_act, размеры и число параметров каждого слоя.

nn.rand_seed(seed)

Фиксирует random seed. Влияет на math.rand и инициализацию весов в nn.mlp/nn.dense.

nn.train(model, X, Y, epochs, lr[, batch_size, loss, optimizer, show_progress, options])

Обучает модель мини-батчами и возвращает средний loss по каждой эпохе.
Оптимизаторы: `"sgd"`, `"momentum"` и `"adam"`; функции потерь: `"mse"`,
`"bce"` и `"cce"`.

Последний аргумент `show_progress` необязателен и по умолчанию равен `false`.
Если передать `true`, U-Ray выводит прогресс-бар и средний loss после каждой
эпохи:

```
history = nn.train(model, X, Y, 100, 0.01, 32, "bce", "adam", true)
```

Последний аргумент `options` включает validation, early stopping, scheduler и
checkpoint лучшей модели. `validation_X` и `validation_Y` обязательны, если
передан `options` с настройками:

```
options = {
    "validation_X": val_X,
    "validation_Y": val_Y,
    "patience": 8,
    "min_delta": 0.0001,
    "lr_patience": 3,
    "lr_factor": 0.5,
    "min_lr": 0.00001,
    "checkpoint": "best-model.json",
    "restore_best": true
}
result = nn.train(
    model, X, Y, 100, 0.01, 32, "cce", "adam", false, options
)
```

`patience` останавливает обучение после указанного числа эпох без улучшения
validation loss; `min_delta` задаёт минимальный размер улучшения. Scheduler
умножает learning rate на `lr_factor` после `lr_patience` таких эпох и не
опускает его ниже `min_lr`. По умолчанию при завершении восстанавливаются веса
эпохи с лучшим validation loss. С `options` функция возвращает словарь с
`train_loss`, `validation_loss`, `validation_accuracy`, `learning_rates`,
`epochs_run`, `best_epoch`, `best_validation_loss` и `stopped_early`.

`checkpoint` атомарно обновляет файл JSON при каждом новом лучшем результате.
Он содержит модель и её веса, но не состояние оптимизатора; это checkpoint
лучшей модели, а не точка возобновления обучения с состоянием Adam/Momentum.
Без `options` `nn.train` сохраняет прежнее поведение и возвращает список loss.

`nn.evaluate(model, X, Y, loss)` возвращает `[средний_loss, accuracy]`.

---

nn: autodiff и составляемые слои

Общий reverse-mode autodiff позволяет строить граф из тензорных операций;
градиенты считаются по графу, а не отдельной реализацией `backward` для каждой
модели.

```uray
weight = nn.parameter([[0.2, -0.4], [0.7, 0.3]])
x = nn.tensor([1.0, 0.0])
logits = nn.matmul(weight, x)
loss = nn.cross_entropy(logits, [1.0, 0.0])
nn.backward(loss)
grad_weight = nn.grad(weight)
nn.sgd_update([weight], 0.01)
nn.zero_grad([weight])
```

`nn.tensor(data[, requires_grad])` создаёт узел графа; `nn.parameter(data)`
создаёт обучаемый параметр. Основные операции: `nn.add`, `nn.sub`,
`nn.multiply`, `nn.divide`, `nn.matmul`, `nn.reshape`, `nn.reduce_sum`,
`nn.index_select`, `nn.index_add`, `nn.mean`, `nn.relu`, `nn.sigmoid`,
`nn.tanh`, `nn.softmax`, `nn.conv2d`, `nn.max_pool2d`, `nn.mse` и
`nn.cross_entropy`. `nn.cross_entropy` принимает
logits и one-hot labels; `nn.cce` по-прежнему принимает вероятности, как и
прежний high-level API. Для `GradTensor` также работают `+`, `-`, `*`, `/`,
`**` с числовой степенью и унарный минус; матричное умножение вызывается как
`nn.matmul(a, b)`. `nn.backward(loss)` освобождает граф после прохода, чтобы
держать расход памяти под контролем; для нового шага нужно выполнить forward
заново.

`nn.index_select(tensor, indices[, axis])` выбирает строки или элементы вдоль
оси; `axis` по умолчанию равен `0`. `nn.index_add(base, indices, updates[,
axis])` возвращает новый тензор и складывает `updates` в выбранные позиции;
повторные индексы суммируются. Обе операции дифференцируемы, индексы должны
быть непустым списком неотрицательных целых в пределах оси. Встроенный native
backend выполняет gather/scatter-add собственными C-ядрами; сторонние ML-
библиотеки не нужны. Эти операции дают основу для пользовательских graph
message-passing слоёв, но сами по себе ещё не означают полной поддержки GNN.

`nn.graph_conv_layer(input_features, output_features, edge_sources,
edge_targets)` — переиспользуемый графовый слой для матрицы признаков
`[num_nodes, features]`. Он усредняет сообщения по входящим рёбрам, применяет
обучаемую линейную проекцию и работает в `nn.sequential`, `nn.save_layers`
и `nn.load_layers`. Для обучения передавай весь граф одним
входом и используй `nn.forward_layers`, `nn.backward` и optimizer-шаг; текущий
`nn.train_layers` ещё не управляет графовыми мини-батчами. Список рёбер
фиксирован в слое; graph batching и attention-based варианты пока требуют
пользовательской композиции.

Для больших многоклассовых задач используйте `nn.cross_entropy_indices(logits,
labels)`: logits имеют форму `[N, C]`, а `labels` — список из `N` целых
индексов классов в диапазоне `0..C-1`. Это даёт тот же softmax cross-entropy,
что и one-hot labels, без создания плотной матрицы меток. Для одного вектора
logits формы `[C]` передайте один индекс класса.

Слои можно собирать в последовательную сеть:

```uray
model = nn.sequential([
    nn.conv2d_layer(1, 8, 3, 1, 1),
    nn.activation_layer("relu"),
    nn.max_pool2d_layer(2, 2),
    nn.flatten_layer(),
    nn.linear_layer(8 * 14 * 14, 10)
])
```

Доступны `linear_layer`, `embedding_layer`, `positional_encoding_layer`,
`conv1d_layer`, `conv2d_layer`, `activation_layer`,
`avg_pool1d_layer`, `avg_pool2d_layer`, `max_pool1d_layer`,
`max_pool2d_layer`, `flatten_layer`,
`batch_norm_layer`, `dropout_layer` и
`residual_layer`. `nn.forward_layers(model, x)` запускает режим оценки, а
`nn.forward_layers(model, x, true)` — обучающий режим. `nn.train_layers`
автоматически включает обучение; `evaluate_layers` и `predict_layers` используют
режим оценки.

`nn.conv1d(input, weights[, bias, stride, padding, dilation])` и
`nn.conv1d_layer(in_channels, out_channels, kernel[, stride, padding, dilation])`
работают с channels-first входом `[batch, channels, length]` (или
`[channels, length]` без batch) и весами `[out_channels, in_channels, kernel]`.
Conv1D дифференцируем; native backend использует прямой C-путь для малых форм и
im2col со встроенным U-Ray GEMM для крупных, а Python backend сохраняет
compositional fallback на U-Ray autograd-операциях. Внешние ML-библиотеки не
нужны. Параметр `dilation` расширяет эффективное окно без изменения числа
весов; значение по умолчанию равно `1`. `examples/conv1d_sequence.ur`
показывает обучение слоя.

`nn.max_pool1d(input, kernel_size[, stride])` и
`nn.max_pool1d_layer(kernel_size[, stride])` принимают `[N,C,L]` или
`[C,L]`, используют окна по последней оси и возвращают градиент к первому
максимуму в окне при совпадении значений. Native backend использует встроенный
C-путь; Python backend не требует NumPy.

`nn.avg_pool1d(input, kernel_size[, stride])` и
`nn.avg_pool1d_layer(kernel_size[, stride])` принимают `[N,C,L]` или `[C,L]`.
Backward равномерно распределяет градиент по элементам окна и суммирует вклады
перекрывающихся окон; Python fallback и встроенный native C-путь поддерживаются
без сторонних ML-библиотек.

`nn.avg_pool2d(input, kernel_size[, stride])` и
`nn.avg_pool2d_layer(kernel_size[, stride])` принимают `[N,C,H,W]` или
`[C,H,W]`. Они усредняют квадратные окна; backward распределяет градиент
равномерно и суммирует вклады перекрывающихся окон. Оба backend не требуют
внешних ML-зависимостей.

`nn.batch_norm_layer(features[, momentum, epsilon, axis])` обучает параметры
масштаба и сдвига и хранит скользящие статистики. По умолчанию нормализуется
последняя ось признаков, например `[batch, features]`; для выхода свёртки
`[batch, channels, height, width]` укажи `axis = 1`. При Dropout с аргументом
`rate` случайные элементы обнуляются только во время обучения, а оставшиеся
масштабируются на `1 / (1 - rate)`.

`nn.embedding_layer(vocabulary_size, embedding_dim)` обучает таблицу токенов.
Входные индексы могут иметь форму `[sequence]` или `[batch, sequence]`;
результат имеет форму `[sequence, embedding_dim]` или
`[batch, sequence, embedding_dim]`. Индексы должны быть целыми числами в
диапазоне словаря. Повторяющиеся токены корректно суммируют градиенты при
обратном проходе. Токенизатор и текстовая предобработка остаются ответственностью
программы.

`nn.positional_encoding_layer(max_length, embedding_dim)` добавляет
фиксированные sinusoidal-позиции и не добавляет обучаемых параметров. Слой
принимает `[sequence, features]` и `[batch, sequence, features]`, требует
совпадения `features` с `embedding_dim` и ограничивает длину значением
`max_length`.

Для рекуррентных сетей доступны `nn.rnn_layer(input_size, hidden_size, num_layers?,
bidirectional?, dropout?)`, `nn.lstm_layer(...)` и `nn.gru_layer(...)`. Они принимают
`[sequence, features]` или batch-first
`[batch, sequence, features]`, возвращают скрытое состояние на каждом шаге и
обучаются через BPTT. Необязательные аргументы `num_layers` и `bidirectional`
создают stacked- и двунаправленный вариант; число выходных признаков равно
`hidden_size` либо `2 * hidden_size`. `dropout` применяется только между
recurrent-слоями во время обучения и только если `num_layers > 1`.

`nn.forward_layers` начинает с нулевых hidden/cell состояний. Для переноса
состояния между чанками используй
`nn.recurrent_forward(layer, sequence, initial_states?, lengths?, training?)`:
результат содержит
`output` и список итоговых `states` в порядке слой/направление. У RNN/GRU каждый
элемент состояния — тензор `[hidden]` или `[batch, hidden]`; у LSTM это структура
`{hidden, cell}`. Эти состояния можно передать следующему вызову. Потоковая
передача состояния между чанками предназначена для однонаправленных сетей.

Для padded batch можно указать длины: `nn.forward_layers(model, x, training,
sequence_lengths)`, где `sequence_lengths` содержит длину каждого примера.
`nn.recurrent_forward` принимает одно целое для unbatched-входа или список длин
для batch. Сеть обрабатывает только валидный префикс каждого примера, выдаёт нули
в padded-позициях и не распространяет через них градиент. Для trainer/test/
inference без позиционных placeholders есть
`nn.train_sequence_layers(model, X, Y, lengths, epochs, lr, batch_size, loss?,
optimizer?, show_progress?)`, `nn.evaluate_sequence_layers(model, X, Y, lengths,
loss?)` и `nn.predict_sequence_layers(model, X, lengths, limit?)`. Loss учитывает
только валидные временные шаги. Validation options пока не поддерживаются в
sequence trainer. Packed-sequence kernels, bucketing и optimized masking пока
отсутствуют.

`nn.residual_layer([...])` принимает непустую последовательность слоёв и
прибавляет её результат к входу. Вход и ветвь должны иметь одинаковую форму.
Вложенные слои входят в `nn.parameters`, обучение и сохранение модели.

Для последовательностей доступны `nn.self_attention_layer(embed_dim, heads,
causal, rotary)` и `nn.transformer_block(embed_dim, heads, hidden_dim, dropout,
causal, rotary)`. Опциональный `rotary=true` применяет RoPE к Q/K после
проекций; в cached decoding позиции берутся из текущей длины KV-cache.
Self-attention работает с формами `[sequence, features]` и
`[batch, sequence, features]`; число признаков должно делиться на число голов.
`nn.embedding_layer` можно поставить перед Transformer-блоком, чтобы напрямую
передавать целочисленные token IDs:

```uray
language_model = nn.sequential([
    nn.embedding_layer(16000, 128),
    nn.positional_encoding_layer(512, 128),
    nn.transformer_block(128, 4, 512, 0.1, true),
    nn.linear_layer(128, 16000)
])
token_ids = [17, 204, 31, 9]
logits = nn.forward_layers(language_model, token_ids)
```

Causal-маска запрещает позиции смотреть на будущие токены. Transformer-блок
содержит pre-LayerNorm, multi-head attention, feed-forward сеть и две residual
связи.

Для encoder–decoder архитектур есть
`nn.transformer_decoder_block(query_dim, context_dim, heads, hidden_dim,
dropout?, causal?)`. Он выполняет pre-LayerNorm causal self-attention по query,
non-causal Cross-Attention к encoder context и feed-forward часть с residual
связями. Передай context через четвёртый аргумент `nn.forward_layers`; параметры
блока включаются в autograd, обучение, checkpoint и multi-input trainer.
`query_padding_mask` маскирует query-токены также как self-attention keys;
`key_padding_mask` маскирует context keys.

Cross-attention доступен как дифференцируемый слой
`nn.cross_attention_layer(query_dim, context_dim, heads?, causal?)`. Передай
контекст отдельным аргументом в `nn.forward_layers(model, query, training,
context, key_padding_mask, query_padding_mask)`. Маски — bool-векторы или
матрицы batch-first, где `true` означает padded/запрещённую позицию; padded keys
не участвуют в attention, а padded queries дают нулевой выход и нулевой градиент.
Для обычного self-attention можно передать одну padding mask четвёртым аргументом.
Параметры cross-attention входят в `nn.parameters` и checkpoint; autograd работает
на Python и native backend, но masked-attention пока использует reference kernel.

Для query/context данных есть high-level API:
`nn.train_cross_attention_layers(model, queries, contexts, targets, epochs, lr,
batch_size, loss?, optimizer?, show_progress?, key_masks?, query_masks?)`,
`nn.evaluate_cross_attention_layers(model, queries, contexts, targets, loss?,
key_masks?, query_masks?)` и `nn.predict_cross_attention_layers(model, queries,
contexts, limit?, key_masks?, query_masks?)`. На каждой итерации batch берётся
одинаковыми индексами из queries, contexts, targets и масок; допустима одна
общая bool-маска ключей/запросов или отдельная маска на пример.

`key_masks` исключают padded encoder positions из attention. `query_masks`
исключают padded decoder positions из loss и accuracy; predict возвращает для них
нулевые вероятности. Все query-позиции batch не могут быть замаскированы
одновременно. API поддерживает `cce`/`bce`/`mse` и `adam`/`sgd`; валидационные
options пока не поддерживаются для multi-input training. Пример:
`examples/cross_attention_training.ur`. Прямой одинарный градиентный шаг остаётся
в `examples/cross_attention.ur`.

Для incremental inference доступны `nn.self_attention_step(layer, token,
cache?, active_mask?)`, `nn.transformer_block_step(block, token, cache?,
active_mask?)` и `nn.transformer_decoder_step(model, token, cache?,
active_mask?)`; для encoder–decoder — `nn.encoder_decoder_step(model, token,
context, context_key_padding_mask?, cache?, active_mask?)` и
`nn.transformer_decoder_block_step(block, token, context,
context_key_padding_mask?, cache?, active_mask?)`. Model-level API хранит отдельный self-
attention K/V cache и encoder-context K/V cache для каждого causal decoder block,
а также текущую позицию. Encoder key/value проекции вычисляются один раз; mask
применяется при каждом шаге отдельно. Positional encoding из модели применяется
автоматически. Пример: `examples/encoder_decoder_cache.ur`.

Cache привязан к тому же объекту модели, весам и неизменённому объекту encoder
context; передавай следующий cache обратно и не меняй эти данные между шагами.
Decoder-only API принимает `active_mask` — bool-вектор по batch: `true` добавляет
токен в KV-cache и увеличивает позицию только этого примера, `false` оставляет
его cache неизменным. Поэтому batch может содержать разные длины и паузы между
шагами; в cache доступны векторы `positions` и per-layer `lengths`. Encoder-
decoder API поддерживает тот же per-example `active_mask`, сохраняя отдельный
self-attention cache и статический encoder-context cache. Результаты неактивных
строк следует игнорировать. Все cache API inference-only: cache и результат
отрезаны от графа autograd. Обучение с cache пока отсутствует. Native backend
использует встроенные C kernels для Q/K/V projection, self-cache append и
attention over uniform projected caches; ragged batches с разными длинами
используют Python reference fallback. Python backend также сохраняет fallback.
Для decoder-only модели см.
`examples/transformer_kv_cache.ur`.

Для autoregressive generation доступен
`nn.generate_tokens(model, prompt, max_new_tokens, eos_token?, temperature?,
top_k?, top_p?)`. `prompt` может быть одним token-вектором или batch token-
векторов разной длины; функция обрабатывает padding через per-example cache
mask и останавливает каждый пример после EOS. `temperature=0` выбирает greedy
argmax; положительная temperature включает sampling, `top_k=0` отключает top-k,
`top_p=1` отключает nucleus-фильтр. `nn.rand_seed` делает sampling
воспроизводимым. Результат содержит только новые token ID в `tokens`, флаги
`finished` и cache после prompt и сгенерированных tokens. API inference-only;
обучение с cache пока не входит. Примеры:
`examples/transformer_generate_greedy.ur` и
`examples/transformer_generate_sampling.ur`.

Для beam search одного prompt доступен
`nn.generate_beam_tokens(model, prompt, max_new_tokens, beam_width, eos_token?,
length_penalty?)`. Он возвращает лучшую последовательность, cumulative
log-probability, статус EOS, финальный cache и список сохранённых beams.
`length_penalty` по умолчанию равен 0; batched beam search и speculative decoding
пока не реализованы. Пример: `examples/transformer_generate_beam.ur`.

```uray
model = nn.sequential([
    nn.batch_norm_layer(32),
    nn.dropout_layer(0.2),
    nn.residual_layer([
        nn.linear_layer(32, 64),
        nn.activation_layer("relu"),
        nn.linear_layer(64, 32)
    ]),
    nn.linear_layer(32, 10)
])
```

```uray
sequence_model = nn.sequential([
    nn.transformer_block(128, 4, 512, 0.1, true),
    nn.linear_layer(128, 32)
])
```

U-Ray-функции также могут комбинировать операции, ветвить и повторно
использовать результаты; для новой дифференцируемой примитивы её прямой и
обратный проход добавляется в ядро.

```uray
history = nn.train_layers(
    model, X, Y, 5, 0.001, 32, "cce", "adam", true
)
metrics = nn.evaluate_layers(model, X, Y, "cce")
probabilities = nn.predict_layers(model, X, 10)
nn.save_layers(model, "model.json")
loaded = nn.load_layers("model.json")
```

`nn.train_layers` поддерживает loss `"cce"`, `"bce"` (логиты) и `"mse"`,
а также `"token_cce"` для next-token обучения. Доступны оптимизаторы
`"adam"`, `"adamw"` и `"sgd"`. `show_progress` по умолчанию включён. Для
изображений укажи `input_shape`, например `[1, 28, 28]`; шкала обновляется по
мини-батчам. Встроенный `native` backend выполняет матричные умножения,
multi-head attention, Conv2D, ReLU и max-pooling в прямом и обратном проходах
через C-ядра; CNN и Transformer можно запускать без NumPy. Остальные операции
autodiff остаются в обычном runtime U-Ray. На Python backend удобно проверять
небольшие датасеты и примеры.

`nn.train_layers` принимает тот же словарь `options`, что и `nn.train`, после
`input_shape`. Например: `nn.train_layers(model, X, Y, 100, 0.001, 32, "cce",
"adam", false, [1, 28, 28], options)`. Для векторов вместо `input_shape`
передай форму одного примера, например `[784]`. Validation, early stopping,
scheduler и восстановление лучших
весов применяются также к CNN/Transformer слоям; их checkpoint сохраняется
через формат `nn.save_layers` вместе со статистиками BatchNorm. Для resume с
Adam используй `nn.adam_state_init(model)`, опцию `"adam_state"` в
`nn.train_layers`, а затем `nn.adam_checkpoint_save(model, state, path)` и
`nn.adam_checkpoint_load(path)`. Загрузчик возвращает словарь `model` и
`optimizer_state`; он сохраняет и проверяет тип оптимизатора, глобальный и
параметрические шаги, формы параметров и оба момента. Старые Adam-checkpoint
без поля `weight_decay` продолжают загружаться.

`nn.train_layers` принимает в `options` `"accumulation_steps"` и
`"max_grad_norm"`. Например, накопление четырёх microbatch перед одним шагом
Adam с global L2 clipping:

```uray
adam_state = nn.adam_state_init(model)
options = {
    "accumulation_steps": 4,
    "max_grad_norm": 1.0,
    "adam_state": adam_state
}
history = nn.train_layers(
    model, X, Y, 10, 0.001, 8, "cce", "adam", false, [2], options
)
nn.adam_checkpoint_save(model, adam_state, "training-checkpoint.json")
```

Последнее неполное окно accumulation корректно усредняется по числу валидных
обучающих единиц, включая токены, оставшиеся после padding mask. Отдельно
доступен `nn.clip_grad_norm(parameters, max_norm)`: он масштабирует весь набор
градиентов по общей L2-норме и возвращает норму до clipping.

Для decoupled weight decay используй AdamW. По умолчанию `weight_decay` равен
`0.01`; его можно задать явно в `options`. Состояние AdamW сохраняет тип и
коэффициент decay в том же полном checkpoint, поэтому при resume коэффициент
восстанавливается из `optimizer_state`, если не передать его заново:

```uray
adamw_state = nn.adam_state_init(model, "adamw", 0.01)
adamw_options = {
    "adam_state": adamw_state,
    "weight_decay": 0.01,
    "accumulation_steps": 4,
    "max_grad_norm": 1.0
}
history = nn.train_layers(
    model, X, Y, 10, 0.001, 8, "token_cce", "adamw", false,
    [sequence_length], adamw_options, sequence_lengths
)
nn.adam_checkpoint_save(model, adamw_state, "gpt-checkpoint.json")
```

AdamW decays parameters independently of the gradient moments. В текущем API
коэффициент применяется ко всем обучаемым параметрам; отдельные группы
параметров без decay пока не настраиваются.

Для экономии памяти активаций добавь `"gradient_checkpointing": true` в
`options`. В backward U-Ray повторно вычисляет forward всей модели и затем
строит градиенты; это увеличивает вычисления, зато не держит полный forward graph
до backward. Сейчас функция работает для моделей без cross-attention/context,
BatchNorm и ненулевого Dropout; эти ограничения проверяются до обучения.

Для CUDA mixed precision передай `"mixed_precision": "float16"` или
`"bfloat16"` в `options`. GEMM forward/backward использует выбранный 16-bit
формат, а результаты, master weights, gradients и Adam state остаются FP32.
FP16 применяет loss scaling (по умолчанию 128; задаётся через `"loss_scale"`),
затем unscale-ит gradients до clipping и Adam. BF16 scaling по умолчанию равен
1; он требует GPU compute capability 8.0+, поэтому T4 поддерживает FP16, но не
BF16. Создай модель и Adam state после выбора `--gpu-dtype=float32`; trainer
отклоняет mixed precision, если master weights или моменты уже имеют другой dtype.

Для текстового pipeline есть dependency-free byte-level BPE:
`nn.bpe_train(corpus, vocab_size, min_frequency?, special_tokens?)`,
`nn.bpe_encode(tokenizer, text)`, `nn.bpe_decode(tokenizer, ids)`,
`nn.bpe_save(tokenizer, path)` и `nn.bpe_load(path)`. Базовые ID 0–255
соответствуют UTF-8 bytes; merge IDs добавляются детерминированно по частоте
(при равенстве выбирается лексикографически меньшая пара). Пользовательские
special tokens, например `["<bos>", "<eos>"]`, остаются атомарными, получают
собственные ID после merge-словаря и round-trip-ятся через save/load. Повторное
обучение на одном corpus детерминировано; tokenizer проверяет структуру
merge-таблицы до encode/decode. Unicode normalization и streaming tokenization
пока не входят в этот API.
`nn.load_text(path)` читает UTF-8 corpus. `nn.causal_lm_dataset(token_ids,
context_length, validation_ratio?, stride?)` сначала делит token stream на
непересекающиеся train/validation части, затем строит causal windows; окна не
переносят target через границу split.
`nn.causal_lm_batch(token_sequences, vocab_size, pad_token_id?)` готовит
shifted input/target token IDs и длины последовательностей. Их можно передать в
`nn.train_layers(..., "token_cce", ..., sequence_lengths)`: loss считает только
валидные next-token позиции, без one-hot матриц; этот режим предназначен для
decoder-only causal LM и пока не совмещается с cross-attention masks.
`nn.evaluate_layers(..., "token_cce", ..., sequence_lengths)` оценивает loss и
token accuracy только по валидным позициям.
Минимальный пример primitives — `examples/llm_training_primitives.ur`;
полный учебный цикл с train/validation, AdamW, checkpoint и generation —
`examples/gpt_training_pipeline.ur`.

Для больших UTF-8 corpora `nn.streaming_causal_lm_dataset(path, tokenizer,
context_length, validation_ratio?, split?, stride?)` повторно читает файл
построчно и выдаёт окна по мере необходимости; train/validation делятся по
границе строк до построения окон. `nn.train_streaming_causal_lm(model, dataset,
epochs, learning_rate, batch_size, optimizer?, show_progress?, options?)`
группирует ограниченное число окон в каждом шаге, включая `accumulation_steps`,
и сохраняет Adam/AdamW moments в переданном `options`. Для validation используй
`nn.evaluate_streaming_causal_lm(model, dataset, batch_size)`.

Окна и полная последовательность token IDs не сохраняются в памяти; в памяти
остаются только текущая строка, окно, текущая группа microbatches и модель.
Токенизатор должен быть обучен заранее: текущий `nn.bpe_train` принимает corpus
в памяти, так что сам этап обучения BPE пока не является потоковым. Пример:
`examples/gpt_streaming_training.ur`.

Сохранение модели включает параметры BatchNorm, running statistics, Dropout и
вложенные residual-ветви; при загрузке восстановленные слои готовы к оценке
или дальнейшему обучению.

Пример всех трёх слоёв в обучаемом классификаторе:

```
./uray examples/residual_regularization.ur
```

Пример обучения Transformer-блока на последовательностях:

```
./uray examples/transformer_sequence.ur
```

Полный пример сверточной сети на MNIST:

```
python3 examples/download_mnist.py
./uray examples/mnist_cnn.ur --backend=native
```

---

nn: загрузка наборов данных

`nn.load_mnist(directory)` читает стандартные IDX-файлы MNIST — сжатые `.gz`
или уже распакованные. Второй аргумент включает скачивание недостающих
архивов с официально используемого зеркала:

```
data = nn.load_mnist("data/mnist", true)
```

Можно вызвать `nn.download_mnist(directory)`, чтобы скачать и проверить MNIST
отдельно от обучения. Загрузка атомарная: незавершённый файл не подменит архив,
а скачанный набор проверяется по заголовкам IDX и ожидаемым размерам выборок.
При стандартном вызове без `true` загрузчик работает офлайн и только читает
файлы из каталога.

`nn.load_csv(path, label_column[, test_ratio[, seed[, normalize[, one_hot[, header]]]]])`
загружает таблицу с числовыми признаками и создаёт воспроизводимые выборки
train/test. `label_column` — имя столбца при заголовке или индекс столбца
(индексы могут быть отрицательными). По умолчанию заголовок включён,
`test_ratio=0.2`, `seed=42`, нормализация и one-hot выключены. При
`normalize=true` признаки масштабируются по минимуму и максимуму train-части;
при `one_hot=true` строковые или числовые метки классов кодируются векторы
one-hot. Без one-hot метки должны быть числовыми и возвращаются как скалярные
векторы, что подходит для регрессии.

Результат содержит `train` и `test` с полями `"X"`, `"Y"` и `"count"`, а также
`"features"`, `"classes"` и, если есть заголовок, `"feature_names"`.
Обычные списки можно сразу передавать в `nn.train`, `nn.evaluate` и
`nn.predict`.

`nn.split(X, Y[, validation_ratio[, test_ratio[, seed[, shuffle]]]])`
разбивает пары данных на `train`, `validation` и `test`. Доли validation/test
относятся ко всему набору; по умолчанию каждая равна `0.1`. Разбиение
воспроизводится с `seed=42`, а `shuffle=false` сохраняет исходный порядок.
Общие индексы и порядок `X`/`Y` сохраняются. Для MNIST создаются ленивые views:
пиксели и метки не копируются в отдельные списки.

```
parts = nn.split(data["train"]["X"], data["train"]["Y"], 0.1, 0.1, 42)
```

`nn.dataloader(X, Y, batch_size[, shuffle[, seed[, drop_last[, transforms]]]])`
создаёт повторно используемый потоковый загрузчик мини-батчей. По умолчанию он
перемешивает примеры с фиксированным `seed=42`, а последний неполный пакет
сохраняет. `drop_last=true` отбрасывает его. Пары `X`/`Y` остаются
синхронизированными; сами примеры материализуются только для текущего пакета.

Необязательный `transforms` — словарь с ключами `"X"` и/или `"Y"`; значение
каждого ключа — список преобразований, применяемых по порядку при чтении
примера. Доступны:

- `{"kind": "scale", "factor": число}` — умножение значений;
- `{"kind": "clip", "min": число, "max": число}` — ограничение диапазона;
- `{"kind": "flatten"}` — превращение вложенного числового списка в вектор;
- `{"kind": "normalize", "mean": число или список, "std": число или список}` —
  стандартизация, при списках статистики задаются для последней оси признаков;
- `{"kind": "one_hot", "classes": число}` — кодирование целой метки в `"Y"`.

`normalize` требует положительный `std`; статистики следует вычислять только
по train-части и использовать те же значения для validation/test, чтобы не
допустить утечки данных. `one_hot` ожидает скалярную метку или список из одного
числа; уже закодированные one-hot метки повторно кодировать не нужно.

```
parts = nn.split(X, Y, 0.1, 0.1, 42)
transforms = {
    "X": [
        {"kind": "scale", "factor": 0.00392156862745098},
        {"kind": "flatten"}
    ],
    "Y": [{"kind": "one_hot", "classes": 10}]
}
train_loader = nn.dataloader(
    parts["train"]["X"], parts["train"]["Y"], 32, true, 42, false, transforms
)
validation_loader = nn.dataloader(
    parts["validation"]["X"], parts["validation"]["Y"],
    32, false, 42, false, transforms
)
history = nn.train(model, train_loader, 20, 0.001, "cce", "adam")
metrics = nn.evaluate(model, validation_loader, "cce")
```

Преобразования сохраняются ленивыми и применяются как при итерации по
загрузчику, так и при передаче его в `nn.train`/`nn.evaluate`. Для крупных
преобразованных MNIST-наборов используй `--backend=numpy`: собственный native
ускоренный путь работает для MNIST без пользовательских преобразований.

```
loader = nn.dataloader(data["train"]["X"], data["train"]["Y"], 32, true, 42)
history = nn.train(model, loader, 20, 0.001, "cce", "adam")
metrics = nn.evaluate(model, loader, "cce")

for batch in loader {
    print(len(batch.X), len(batch.Y))
}
```

Для `nn.train` с загрузчиком используется форма
`nn.train(model, loader, epochs, lr[, loss[, optimizer[, show_progress[, options]]]])`;
размер пакета, shuffle, seed и `drop_last` берутся из загрузчика. Форма с
отдельными `X` и `Y` остаётся без изменений.

```
import nn

data = nn.load_csv(
    "examples/tabular_classification.csv",
    "class",
    0.2,
    42,
    true,
    true,
    true
)
model = nn.mlp([data["features"], 16, len(data["classes"])], "relu", "softmax")
history = nn.train(
    model, data["train"]["X"], data["train"]["Y"],
    20, 0.001, 16, "cce", "adam"
)
metrics = nn.evaluate(model, data["test"]["X"], data["test"]["Y"], "cce")
```

Для MNIST каталог содержит четыре стандартных файла:

```
train-images-idx3-ubyte.gz
train-labels-idx1-ubyte.gz
t10k-images-idx3-ubyte.gz
t10k-labels-idx1-ubyte.gz
```

Результат `nn.load_mnist` — словарь `{"train": split, "test": split}`. В каждом `split` доступны
`"X"` (изображения), `"Y"` (метки one-hot), `"count"`, `"rows"` и `"columns"`.
Изображения хранятся компактно и нормализуются в диапазон `[0, 1]` по мере
обработки мини-батчей, а не копируются целиком в Python-списки.

```
import nn

data = nn.load_mnist("data/mnist")
train = data["train"]
test = data["test"]

model = nn.mlp([784, 64, 10], "relu", "softmax")
history = nn.train(
    model, train["X"], train["Y"],
    5, 0.001, 128, "cce", "adam", true
)
metrics = nn.evaluate(model, test["X"], test["Y"], "cce")
image = nn.sample(test["X"], 0)
scores = nn.predict(model, [image])
```

`nn.sample(view, index)` возвращает одно нормализованное изображение или
вектор-метку. `nn.predict(model, X[, limit])` возвращает вероятности классов;
необязательный `limit` ограничивает число предсказаний.

Для обычной MLP можно обучать полный MNIST встроенным нативным CPU backend без
NumPy. При первом запуске нужен системный C-компилятор (`cc`, `clang` или
`gcc`); исходник ядра входит в U-Ray и кэшируется после сборки:

```
python3 examples/download_mnist.py
./uray examples/mnist.ur --backend=native
```

Этот backend ускоряет `nn.mlp`, `nn.train`, `nn.evaluate` и `nn.predict`, а
также `matmul`, Conv2D, ReLU и max-pooling в обучаемых `nn.sequential`-моделях.
AVX-512 и AVX2 выбираются автоматически, иначе используется переносимый
скалярный код. Пример CNN на полном MNIST также работает без NumPy:

```
./uray examples/mnist_cnn.ur --backend=native
```

Для сравнения полного обучения и оценки MLP на всех 60 000 train и 10 000 test
изображениях запусти:

```
python3 benchmarks/benchmark_mnist.py
```

Для контрольной стороны этого замера нужен NumPy; сам запуск U-Ray с
`--backend=native` его не использует. Скрипт сравнивает одинаковую модель и
один цикл train+evaluate, а также показывает отношение времени нативного
backend к NumPy на текущем компьютере.

### Необязательный GPU backend

GPU выключен по умолчанию. Если установлен CuPy, подходящий к версии CUDA на
системе, и доступна совместимая видеокарта, GPU можно включить для любого
поддерживаемого графа `nn.train` или `nn.train_layers` — режим не ограничен MLP:

```
./uray gpu active examples/mnist.ur
```

`uray gpu off examples/mnist.ur` явно запускает программу на CPU. `uray gpu
active` и `uray gpu off` без файла открывают REPL в выбранном режиме. Обычные
запуски U-Ray тоже используют CPU, пока GPU отдельно не включён; CuPy для
CPU-режимов не нужен.

GPU-путь проверяется на MLP, Conv2D CNN, embedding+Transformer, causal
Transformer, recurrent sequence, diffusion training и BPE→causal-LM training.
Базовые tensor/autograd результаты, градиенты, Adam moments и поддерживаемые
свёртки сохраняются в выбранном backend между операциями, вместо немедленного
преобразования каждого результата во вложенные Python-списки. Явные обращения
к `to_list()` или `item()`, сериализация checkpoint и
операции с Python-only логикой могут переносить данные на CPU; некоторые
вычисления также пока используют CPU.
Self-attention и cross-attention Transformer имеют векторизованные GPU
forward/backward: Q/K/V и output projections, attention scores/softmax,
causal/key/query padding masks и RoPE. Cross-attention используется decoder
блоками и `nn.train_cross_attention_layers`; этот путь не обходит вычисления
через Python-цикл по токенам. Публичные `nn.predict_*` возвращают обычные
вложенные списки языка, поэтому перед выдачей результата явно копируют
предсказания на CPU.
Это покрытие относится к full-sequence forward/backward и обучению.
Авторегрессионные `nn.self_attention_step` и decoder-only
`nn.transformer_block_step`, а также encoder-decoder
`nn.encoder_decoder_step` с `transformer_decoder_block` используют
backend-массивы для self-/cross-attention и KV-cache. Greedy, temperature,
top-k и top-p выбор следующего токена в `nn.generate_tokens`, а также
вычисление top beam-кандидатов в `nn.generate_beam_tokens` выполняются на
выбранном backend. Выбранные token IDs/beam scores копируются в язык на
каждом шаге; Python управляет циклом декодирования, ветвлением beam search и
разной длиной cache в batch.
`nn.transformer_decoder_step` остаётся API для decoder-only моделей; для
encoder-decoder блоков используйте `nn.encoder_decoder_step`.
Скалярные результаты reduction/loss остаются 0-D массивами выбранного backend;
вызов `item()` или явное преобразование к Python-числу считывает их и
синхронизирует устройство.
Dense и sparse (`cross_entropy_indices`) cross-entropy используют
векторизованные вычисления GPU для loss и градиентов, без Python-цикла по
классам.
Поэтому GPU-режим модель-независим по API, но не означает, что каждый оператор
выполняется на GPU или что маленькая модель станет быстрее.

Если CuPy, CUDA runtime или устройство недоступны, U-Ray сообщает, что GPU
режим недоступен, и продолжает выполнение на CPU. При GPU-запуске CPU fallback
сначала пробует встроенный `native` backend, а если его нельзя собрать —
использует `python`.

Для прямого выбора backend также остаётся флаг `--backend=gpu`:
`./uray examples/mnist.ur --backend=gpu`.

Проверить CUDA-устройство и выполнить короткий GPU smoke-test можно командой
`./uray doctor`. Отдельный обучающий smoke-test, который автоматически
пропускается без видеокарты, запускается так:
`python3 -m unittest discover -s tests -p 'test_gpu_smoke.py'`.

Профилировщик `uray profile FILE --backend=gpu` укажет реально выбранный
backend. Сравнивай GPU и CPU после прогрева и на достаточно больших батчах:
передача данных и запуск CUDA-ядер могут быть дороже вычисления на маленьких
моделях. Аппаратные бенчмарки требуют реальной CUDA-видеокарты.

Для замера Conv2D forward+backward на изображениях 28×28 и восьми фильтрах
3×3 используй:

```
python3 benchmarks/benchmark_conv2d.py
```

`nn.conv2d_layer(in_channels, out_channels, kernel, stride, padding, groups)`
поддерживает grouped convolution; при `groups == in_channels` получается
depthwise convolution (число выходных каналов должно делиться на `groups`).
Вес слоя имеет форму `[out_channels, in_channels/groups, kernel_h, kernel_w]`.
Пример запуска без NumPy:

```
./uray examples/grouped_conv2d.ur --backend=native
```

Для объёмов NCDHW доступны `nn.conv3d` и последовательный слой
`nn.conv3d_layer(in_channels, out_channels, kernel, stride, padding)`.
`kernel` принимает одно число или `[depth, height, width]`; stride и padding
пока скалярные и одинаковы по трём осям. Forward/backward работают на Python и
встроенном C backend без NumPy. Groups, dilation и tuple-значения stride/padding
пока не поддерживаются. Запускаемый пример:

```
./uray examples/conv3d_volume.ur --backend=native
```

Для downsampling 3D-объёмов доступны `nn.max_pool3d` и `nn.avg_pool3d`, а также
`nn.max_pool3d_layer(kernel, stride)` и `nn.avg_pool3d_layer(kernel, stride)`.
Вход может иметь форму CDHW или NCDHW; kernel и stride — положительные скаляры,
padding пока отсутствует. Native C backend реализует forward/backward обеих
операций. Пример объединяет оба слоя:

```
./uray examples/pooling3d_volume.ur --backend=native
```

Для decoder/generator-блоков доступен `nn.conv_transpose2d` и слой
`nn.conv_transpose2d_layer(in_channels, out_channels, kernel, stride, padding,
output_padding)`. Kernel — число или `[height, width]`; stride/padding и
output_padding пока скалярные. Веса имеют форму `[in_channels, out_channels,
kernel_h, kernel_w]`; output size следует формуле `(input-1)*stride - 2*padding
+ kernel + output_padding`. Нативный C backend реализует forward/backward.
`output_padding` должен быть меньше stride. Groups, dilation и tuple-параметры
stride/padding пока не поддерживаются.

```
./uray examples/conv_transpose2d.ur --backend=native
```

Одномерный decoder-вариант доступен как `nn.conv_transpose1d` и
`nn.conv_transpose1d_layer(in_channels, out_channels, kernel, stride, padding,
output_padding)`. Формы — CL/NCL для входа и `[in_channels, out_channels,
kernel]` для весов; длина выхода вычисляется по той же формуле. Native C backend
поддерживает forward/backward, `output_padding < stride`; groups и dilation пока
не реализованы.

```
./uray examples/conv_transpose1d.ur --backend=native
```

Для volumetric decoder-блоков доступен `nn.conv_transpose3d` и
`nn.conv_transpose3d_layer(in_channels, out_channels, kernel, stride, padding,
output_padding)`. Вход принимает CDHW/NCDHW, веса имеют форму
`[in_channels, out_channels, kernel_d, kernel_h, kernel_w]`. Kernel — число
или тройка; stride/padding/output_padding пока одинаковы по всем трём осям.
Native C backend поддерживает прямой и обратный проход, `output_padding <
stride`; groups и dilation пока не реализованы.

```
./uray examples/conv_transpose3d.ur --backend=native
```

Для U-Net-подобных decoder-блоков доступен `nn.upsample_nearest2d(input,
scale_factor)` и `nn.upsample_nearest2d_layer(scale_factor)`. Вход принимает
CHW/NCHW; scale factor — положительное целое число или пара целых `[scale_h,
scale_w]`. Forward копирует значения ближайшего соседа, backward суммирует
градиенты повторённых ячеек. Native C реализация не добавляет стороннюю
зависимость. Аналогичные операции доступны для одномерных sequence-тензоров
через `nn.upsample_nearest1d`/`nn.upsample_nearest1d_layer` с целым scale factor
и для CDHW/NCDHW volume-тензоров через `nn.upsample_nearest3d`/
`nn.upsample_nearest3d_layer` с целым scale factor или тройкой масштабов.
Для bilinear 2D доступны `nn.upsample_bilinear2d(input, scale_factor,
align_corners=false)` и `nn.upsample_bilinear2d_layer(scale_factor,
align_corners=false)`. `align_corners=false` использует half-pixel
координатную схему и граничное ограничение; `true` совмещает угловые пиксели.
Backward распределяет градиент по четырём соседним пикселям. Для volume доступны
`nn.upsample_trilinear3d(input, scale_factor, align_corners=false)` и
`nn.upsample_trilinear3d_layer(scale_factor, align_corners=false)`. Вход
принимает CDHW/NCDHW, масштаб — целое число или тройку; backward распределяет
градиент по восьми соседним voxel. Оба интерполятора реализованы в native C
без обязательной ML-зависимости. Antialias и дробные коэффициенты пока не
поддерживаются.

```
./uray examples/upsample_nearest2d.ur --backend=native
./uray examples/upsample_nearest1d.ur --backend=native
./uray examples/upsample_nearest3d.ur --backend=native
./uray examples/upsample_bilinear2d.ur --backend=native
./uray examples/upsample_trilinear3d.ur --backend=native
```

Для VAE доступны `nn.reparameterize(mean, log_variance[, epsilon])` и
`nn.kl_divergence_standard_normal(mean, log_variance)`. При отсутствии `epsilon`
первый вызов использует стандартный normal sampler из встроенного RNG
(`nn.rand_seed` задаёт seed); явный `epsilon` позволяет воспроизводить тесты.
Оба входа должны иметь одинаковую непустую форму. KL складывает латентные
признаки по последней оси и усредняет по ведущим batch-осям, с аналитическими
градиентами для `mean` и `log_variance`. Эти кирпичики не означают, что U-Ray
уже поставляет готовую каноническую VAE: encoder, decoder и reconstruction
objective собираются из остальных дифференцируемых операций.
Пример [`examples/vae_train.ur`](../examples/vae_train.ur) собирает и обучает
маленький encoder–latent sampler–decoder вручную через встроенные
`nn.forward_layers`, `nn.backward` и SGD, без NumPy/PyTorch.

Для diffusion-моделей доступны встроенные `nn.diffusion_schedule(steps,
beta_start=0.0001, beta_end=0.02)` с линейными betas и
`nn.diffusion_cosine_schedule(steps, offset=0.008)`, а также дифференцируемый
`nn.diffusion_q_sample(schedule, clean, timesteps, noise)`. Каждый schedule
строит соответствующие betas и cumulative alpha-bars; `timesteps` — индекс для одного
тензора или список индексов по первой batch-оси. Forward вычисляет
`sqrt(alpha_bar[t])*clean + sqrt(1-alpha_bar[t])*noise`, backward передаёт
градиенты к `clean` и `noise`.

`nn.diffusion_p_sample(schedule, noisy, timesteps, predicted_noise[, noise])`
делает один DDPM reverse step по оценке шума модели. Если `noise` передан,
результат воспроизводим; иначе U-Ray создаёт Gaussian noise встроенным
генератором. Градиенты проходят к `noisy` и `predicted_noise`. Полный цикл
обратного сэмплирования и готовый noise-prediction trainer пока не реализованы;
пример
[`examples/diffusion_forward.ur`](../examples/diffusion_forward.ur) проверяет
forward-process, reverse step и градиенты.

[`examples/diffusion_train.ur`](../examples/diffusion_train.ur) показывает
минимальный end-to-end recipe: MLP предсказывает epsilon по noisy sample и
timestep, обучение использует встроенные autodiff, MSE и SGD, после чего
запускается обратный sampling loop. Данные одномерные и синтетические; пример
не является production или изображенческой DDPM-моделью.

Этот сравнительный скрипт тоже использует NumPy только как контрольный backend.

Чтобы сравнить полный цикл train+evaluate для CNN с одинаковыми весами и
параметрами, используй:

```
python3 benchmarks/benchmark_cnn.py
```

По умолчанию скрипт берёт первые 1 024 train и test изображения для быстрой
проверки. Флаг `--full` запускает сравнение на всех 60 000 train и 10 000 test
изображениях. Он отдельно показывает время обучения и оценки, отношение
native/NumPy и точность обеих моделей. Цель по умолчанию — native не должен
отставать от NumPy больше чем на 5 секунд; более быстрый результат проходит:

```
python3 benchmarks/benchmark_cnn.py --full --max-slowdown-seconds 5
```

Для сравнения Transformer backend на воспроизводимом sequence-regression наборе
запусти:

```
python3 benchmarks/benchmark_transformer.py
```

Скрипт прогревает каждый backend, сравнивает медиану нескольких полных циклов
train+evaluate и по умолчанию сообщает `PASS`, если native не медленнее NumPy
более чем в 1,5 раза. Размеры последовательности, модели, выборки и число
повторов можно менять через CLI-флаги. NumPy нужен только для контрольного
замера; `--backend=native` выполняет attention встроенным C-ядром.

---

nn: оптимизаторы

SGD

```
nn.sgd_step(model, grads, lr)
```

W -= lr * grad_W, b -= lr * grad_b. Обновляет модель на месте.

Momentum SGD

```
state = nn.momentum_init(model)
nn.momentum_step(model, grads, state, lr, momentum)
```

v = momentum * v - lr * grad, W += v. state — отдельный объект, должен передаваться при каждом шаге.

Adam

```
state = nn.adam_init(model)
nn.adam_step(model, grads, state, lr)
nn.adam_step(model, grads, state, lr, beta1, beta2, eps)  // с параметрами
```

С bias correction. По умолчанию: beta1=0.9, beta2=0.999, eps=1e-8. state — отдельный объект.

---

nn: сохранение моделей

nn.save(model, path)

Сохраняет модель в JSON. Возвращает абсолютный путь.

· Относительный путь ("model.json") → рядом с .ur-файлом
· Абсолютный ("/tmp/model.json") → как есть

```
saved = nn.save(model, "xor_model.json")
print(saved)  // /полный/путь/xor_model.json
```

nn.load(path)

Загружает модель из JSON. Пути — по тем же правилам.

```
loaded = nn.load("xor_model.json")
```

`nn.export_pytorch(model, path)` экспортирует модель в PyTorch checkpoint `.pt`.
Требуется необязательная зависимость PyTorch:

```
nn.export_pytorch(model, "model.pt")
```

Checkpoint содержит размеры слоёв, активации и `state_dict` с ключами
`layers.N.weight` и `layers.N.bias` в стандартной для `torch.nn.Linear` форме.
Чтобы загрузить его, создайте PyTorch-модуль с `torch.nn.ModuleList` слоёв
`layers`, затем вызовите `load_state_dict(checkpoint["state_dict"])`.
U-Ray не загружает `.pt` обратно; состояние оптимизатора также не экспортируется.

---

Контракт skip_last_act

nn.backward_mlp(model, cache, grad_out, skip_last_act) — четвёртый аргумент (по умолчанию false).

· skip_last_act=true — grad_out это dL/dz_N (градиент по входу последней активации). Активация последнего слоя не применяется повторно.
  · С bce_grad (BCE+sigmoid), cce_grad (CCE+softmax), mse_grad + out_act="linear".
· skip_last_act=false — grad_out это dL/dyhat. Активация применяется (цепное правило).
  · С mse_grad + out_act="sigmoid".

Правило: bce_grad/cce_grad — всегда true. mse_grad + sigmoid — false. mse_grad + linear — true.

---

Состояние оптимизатора и save/load

nn.save(model, path) сохраняет только модель (layers, act, out_act, version). Состояние оптимизатора (state от nn.adam_init/nn.momentum_init) не сохраняется.

При загрузке модели и продолжении обучения:

· state создаётся заново (m=0, v=0, t=0 для Adam).
· Adam «начинает с нуля» — корректно для нового обучения, но не для продолжения.

---

Численная устойчивость

· nn.softmax — вычитает максимум (log-sum-exp), не переполняется.
· nn.sigmoid — стабильная реализация, не переполняется.
· nn.bce/nn.cce — клиппинг eps = 1e-12, не -inf.
· nn.adam_step — eps = 1e-8, не NaN при grad = 0.

---

Формат JSON

```json
{
  "version": 1,
  "act": "leaky_relu",
  "out_act": "sigmoid",
  "layers": [
    {"W": [[...], ...], "b": [...]},
    ...
  ]
}
```

load принимает файлы без version (обратная совместимость) и отклоняет version > 1 с понятной ошибкой.

---

Рецепты

Линейный классификатор (перцептрон)

```
import nn

X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
Y = [0.0, 1.0, 1.0, 1.0]

layer = nn.dense(2, 1)
lr = 0.5

for epoch in range(200) {
    for i in range(len(X)) {
        z = nn.forward(layer, X[i])
        yhat = nn.sigmoid(z[0])
        err = yhat - Y[i]
        for j in range(2) {
            layer["W"][0][j] = layer["W"][0][j] - lr * err * X[i][j]
        }
        layer["b"][0] = layer["b"][0] - lr * err
    }
}
```

Многослойная сеть (XOR)

```
import nn

X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
Y = [0.0, 1.0, 1.0, 0.0]

model = nn.mlp([2, 4, 1], "sigmoid")
lr = 0.5

for epoch in range(2000) {
    for i in range(len(X)) {
        cache = nn.forward_mlp(model, X[i])
        yhat = cache[len(cache) - 1]
        grads = nn.backward_mlp(model, cache, nn.mse_grad(yhat, [Y[i]]))
        nn.sgd_step(model, grads, lr)
    }
}
```

Спирали (нелинейная классификация, Adam)

```
import math
import nn

nn.rand_seed(42)

X = []
Y = []
for i in range(100) {
    t = 3.0 * math.pi * i / 100
    r = 0.1 + 0.9 * i / 100
    push(X, [r * math.cos(t), r * math.sin(t)])
    push(Y, 0.0)
    push(X, [r * math.cos(t + math.pi), r * math.sin(t + math.pi)])
    push(Y, 1.0)
}

model = nn.mlp([2, 8, 8, 1], "leaky_relu")
state = nn.adam_init(model)
for epoch in range(2000) {
    for i in range(len(X)) {
        cache = nn.forward_mlp(model, X[i])
        yhat = cache[len(cache) - 1]
        grads = nn.backward_mlp(model, cache, nn.bce_grad(yhat, [Y[i]]), true)
        nn.adam_step(model, grads, state, 0.01)
    }
}
```

Многоклассовая классификация (softmax + Adam)

```
import nn

model = nn.mlp([2, 16, 16, 3], "leaky_relu", "softmax")
state = nn.adam_init(model)

for epoch in range(2000) {
    for i in range(len(X)) {
        cache = nn.forward_mlp(model, X[i])
        yhat = cache[len(cache) - 1]
        grads = nn.backward_mlp(model, cache, nn.cce_grad(yhat, Y[i]), true)
        nn.adam_step(model, grads, state, 0.01)
    }
}
```

Сохранение и загрузка

```
import nn

model = nn.mlp([2, 4, 1], "sigmoid")
// ... обучение ...

path = nn.save(model, "model.json")
print("сохранено в", path)

loaded = nn.load("model.json")
cache = nn.forward_mlp(loaded, [0.0, 1.0])
print(cache[len(cache) - 1])
```

Регрессия (linear + MSE)

```
import nn

X = [0.0, 1.0, 2.0, 3.0]
Y = [1.0, 3.0, 5.0, 7.0]   // y = 2x + 1

model = nn.mlp([1, 16, 1], "leaky_relu", "linear")
state = nn.adam_init(model)

for epoch in range(2000) {
    for i in range(len(X)) {
        cache = nn.forward_mlp(model, [X[i]])
        yhat = cache[len(cache) - 1]
        grads = nn.backward_mlp(model, cache, nn.mse_grad(yhat, [Y[i]]), true)
        nn.adam_step(model, grads, state, 0.01)
    }
}
```
