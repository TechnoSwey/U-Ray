# Карта поддержки нейросетевых архитектур U-Ray

Этот документ фиксирует проверяемую базу и порядок расширения ML-примитивов.
Каталог пользователя содержит **37 семейств и 870 перечисленных названий**;
часть названий повторяется между областями. Это не 870 отдельных встроенных
классов: как и в PyTorch, архитектуры должны собираться из слоёв, операций,
автодифференцирования и пользовательского кода.

## Что означает статус

- **Частично** — есть общие слои или операции, но не хватает примитивов,
  необходимых для заявленного семейства целиком.
- **Основа есть** — базовые блоки доступны и могут комбинироваться, но
  специализированные варианты не реализованы или не проверены.
- **Пробел** — критического дифференцируемого примитива пока нет.

Семейство считается поддержанным не по наличию имени в API, а когда есть
запускаемый пример без сторонних ML-зависимостей, проверка forward/backward,
обучение и сохранение/загрузка модели.

## Начальная карта по списку

| № | Семейство | Статус сейчас | Главный недостающий блок |
|---:|---|---|---|
| 1 | Классические сети | Основа есть | Специализированные семейства и полноценные train/eval workflows |
| 2 | Transformer | Частично | Cache-aware training, variable-length encoder-decoder, temperature/top-k/top-p sampling |
| 3 | Рекуррентные сети | Частично | Packed kernels, bucketing, optimized masking и streaming bidirectional |
| 4 | Свёрточные сети | Частично | Antialiased interpolation and vector-valued resizing |
| 5 | GAN | Основа есть | Стабильные adversarial losses и независимые оптимизаторы |
| 6 | Вариационные автоэнкодеры | Частично | Canonical trainable model, decoder and reconstruction objective |
| 7 | Автоэнкодеры | Основа есть | Маскирование и специализированные reconstruction losses |
| 8 | Диффузионные модели | Частично | Высокоразмерные/реальные данные, условная генерация и масштабирование |
| 9 | Авторегрессионные модели | Частично | Sampling, causal loss и KV-cache |
| 10 | Normalizing flows | Частично | Arbitrary-depth Glow, differentiable MAF inverse and spline flows |
| 11 | Графовые сети | Частично | Graph batching, graph attention и специализированные sparse operators |
| 12 | Сети с внешней памятью | Основа есть | Full differentiable controller integration |
| 13 | Спайковые сети | Частично | Heterosynaptic plasticity and broader STDP variants |
| 14 | Физика и дифференциальные уравнения | Частично | Adaptive/stiff ODE solvers and higher-order input derivatives |
| 15 | State Space Models | Частично | Compiled parallel scan and structured long-sequence kernels |
| 16 | Liquid-сети | Пробел | Непрерывное время и обучаемая динамика состояния |
| 17 | Гибридные сети | Частично | Примитивы из соответствующих базовых семейств |
| 18 | Модульные и динамические сети | Частично | Conditional routing, sparse experts и переменные пути |
| 19 | Meta-learning | Частично | Дифференцируемые inner-loop оптимизаторы и второй порядок |
| 20 | Сети с вниманием | Частично | Cross/local/sparse/linear attention и masking-варианты |
| 21 | Нейросимвольные системы | Частично | Дифференцируемые логические и вероятностные операции |
| 22 | Reinforcement learning | Частично | Автоматизированные policy/value loops и RL-объективы |
| 23 | Мультимодальные сети | Частично | Embedding модальностей, fusion и cross-attention |
| 24 | Компьютерное зрение | Частично | Detection, upsampling, RoI и специализированные backbone |
| 25 | Аудио и речь | Частично | CTC, спектральные операции и streaming state |
| 26 | Видео | Пробел | 3D-temporal operations и эффективные video attention blocks |
| 27 | Временные ряды | Частично | Temporal convolution, patching и probabilistic forecasting |
| 28 | Точки и 3D | Пробел | Point gather, neighborhood query и sparse 3D convolution |
| 29 | Биологически вдохновлённые | Пробел | Событийные состояния и специализированные пластичности |
| 30 | Оптимизация и поиск | Частично | Дифференцируемая сортировка и комбинаторные операции |
| 31 | Энергетические модели | Частично | Sampler kernels и специализированные contrastive objectives |
| 32 | Кластеризация и самоорганизация | Частично | Прототипы, online assignments и self-supervised losses |
| 33 | Контрастивное/самообучение | Частично | Contrastive losses, batch negatives и stop-gradient варианты |
| 34 | Научные вычисления | Частично | Derivatives, Fourier operators и PDE-специфичные kernels |
| 35 | Специализированная математика | Пробел | Complex, tensor-network и implicit-function primitives |
| 36 | Ограниченные ресурсы | Частично | Quantization, sparse tensors и pruning-aware kernels |
| 37 | Агентные системы | Частично | State/memory APIs, rollout loops и multi-agent objectives |

**Уже доступные основы:** дифференцируемые dense-слои, dilated/compositional Conv1D,
Conv2D с группами и depthwise-вариантом, Conv3D, ConvTranspose1D/2D/3D,
AvgPool1D/2D/3D,
MaxPool1D/2D/3D, nearest-neighbor 1D/2D/3D upsampling,
bilinear 2D and trilinear 3D resize,
BatchNorm, LayerNorm, Dropout, residual-ветви, multi-head self-attention with
causal KV-cache, integrated RoPE, and rotary cached decoding,
Transformer-блоки, rotary and fixed sinusoidal positional encoding,
RNN/LSTM/GRU sequence layers, differentiable `nn.index_select`/`nn.index_add` для
gather/scatter-add, losses и Adam/SGD. Обучаемая таблица embeddings принимает
целочисленные token IDs. VAE-путь включает `nn.reparameterize` и
`nn.kl_divergence_standard_normal` с аналитическими градиентами; diffusion —
linear и cosine noise schedules, дифференцируемые forward `q_sample` и DDPM
reverse `p_sample`, плюс учебный epsilon-predictor на синтетических данных.
RBF-сети получили дифференцируемое Gaussian basis mapping `nn.rbf_features`
с градиентами к входам и центрам; SOM — `nn.som_bmu` и Gaussian-neighborhood
`nn.som_update`; PNN — Gaussian-kernel inference через `nn.pnn_predict`;
Growing Neural Gas — online winner/neighborhood adaptation `nn.gng_step`
и разделение наиболее ошибочного ребра `nn.gng_insert`; ELM — fixed tanh
hidden mapping `nn.elm_features` и closed-form ridge output solve `nn.elm_solve`.
ART1 — бинарный resonance category search/update через `nn.art1_step`.
Hopfield — Hebbian storage, associative recall и energy calculation через
`nn.hopfield_store`, `nn.hopfield_recall` и `nn.hopfield_energy`.
Content-addressable memory получил differentiable softmax read weights,
weighted write interpolation и NTM-style erase/add через `nn.memory_read`,
`nn.memory_write` и `nn.memory_update`. NTM temporal-link update,
precedence vectors и differentiable forward/backward traversal теперь доступны
через `nn.memory_link_update` и `nn.memory_link_read`; usage/free-gate updates
доступны через `nn.memory_usage_update`, least-used-slot allocation — через
`nn.memory_allocation`, а content/allocation mixing — через
`nn.memory_write_weights`. Content/forward/backward read-mode mixture доступна
через `nn.memory_read_weights`. Полная differentiable controller-интеграция
остаётся открытой.
Spiking networks получили LIF state update с threshold/reset и triangular
surrogate gradients через `nn.lif_step`, per-neuron trainable thresholds,
dense/recurrent multi-neuron connections and sequence training through time.
Trace-based pair STDP with bounded weights is available through
`nn.stdp_step`, including bounded reward modulation; heterosynaptic plasticity
and broader STDP variants пока не реализованы.
Diagonal state-space recurrence is available through `nn.ssm_scan` with
differentiable BPTT across input, state-decay, projection and initial-state
parameters. Dense state transitions are available through
`nn.ssm_linear_scan`; input-selective diagonal gates are available through
`nn.selective_ssm_scan`. Diagonal affine recurrences also have an associative
prefix implementation through `nn.ssm_associative_scan`; its current pure-CPU
runtime executes the scan stages serially. Compiled parallel and structured
long-sequence kernels remain open.
Neural ODEs have a fixed-step RK4 solver for a trainable tanh dense vector
field through `nn.neural_ode_rk4`, with BPTT gradients for the initial state
and field parameters. Adaptive/stiff solvers and derivatives with respect to
time or solver controls remain open.
Affine normalizing flow получил обратимый и differentiable coupling transform,
Gaussian log-density и end-to-end maximum-likelihood обучение. Добавлен
RealNVP-style conditioned affine block и MAF с causal conditioner получили
обучаемый forward; inverse MAF пока inference-only. Glow включает ActNorm,
reversible squeeze/unsqueeze, spatial channel mixing с log-determinant и
channel-wise affine coupling на spatial tensors, плюс differentiable
factor-out split/merge. Реализованы runnable двухуровневый Glow-like image
flow и двухслойный convolutional affine conditioner на Conv2D с обратным
roundtrip.
Arbitrary depth остаётся пробелом; spline flows и richer base distributions
тоже не реализованы.
RBM получил stochastic CD-k с Bernoulli Gibbs chain и обучающим примером;
persistent CD, exact likelihood и log-likelihood evaluation пока не реализованы.

## Очерёдность расширения

1. **Последовательности и текст:** packed/variable-length recurrent sequences,
   recurrent dropout, cross-attention, causal loss и sampling.
2. **Полноценные свёртки:** antialiased/vector-valued interpolation with
   corresponding gradients.
3. **Графы и разреженность:** gather/scatter-add, segment reductions, sparse
   матричные операции и message passing.
4. **Генеративные модели:** распределения, reparameterization, KL/log-prob,
   нормализующие потоки, diffusion schedules и sampling.
5. **Временные/научные модели:** scan и SSM kernels, ODE-интеграторы,
   производные по входу и специализированные Fourier/3D-операции.
6. **Архитектурные наборы:** собирать и проверять канонические модели
   (ResNet/U-Net, GPT/BERT-подобные, GAN/VAE, GNN, SSM) поверх примитивов.

Новый примитив должен иметь тесты формы, граничных случаев и градиентов на
Python и native backend, а также хотя бы один работающий пример. Название
архитектуры не получает статус «поддерживается» только за счёт совместимой
сигнатуры API.
