# U-Ray performance benchmarks: NumPy and PyTorch

Набор сравнивает встроенный `native` backend U-Ray с NumPy и, для отдельных
сценариев, PyTorch на одной машине и одинаковых входных данных. Он измеряет
численные ядра и полноценные ML-процессы; результаты разных задач нельзя
сводить к заявлению «U-Ray быстрее вообще».

## Запуск

Из корня репозитория:

```bash
python3 benchmarks/benchmark_matmul.py
python3 benchmarks/benchmark_conv2d.py
python3 benchmarks/benchmark_torch_kernels.py
python3 benchmarks/benchmark_transformer.py
python3 benchmarks/benchmark_cached_decode.py
python3 benchmarks/benchmark_decoder_block_step.py
python3 examples/download_mnist.py
python3 benchmarks/benchmark_mnist.py --data-dir examples/data/mnist
python3 benchmarks/benchmark_cnn.py --data-dir examples/data/mnist
```

MNIST-запуски дольше. Для MLP можно ограничить выборку через
`--train-samples`/`--test-samples` и задать `--epochs`; для CNN доступны
`--full`, те же лимиты выборки и `--epochs`. У обоих ML-сценариев есть
`--iterations` и `--warmups`; дополнительные повторы повышают устойчивость
результата, но увеличивают время обучения пропорционально. Чтение датасета и
генерация синтетических входов не входят в измеряемый интервал.

Для проверки крупных decoder widths benchmark поддерживает тот же CLI:

```bash
python3 benchmarks/benchmark_decoder_block_step.py \
  --features 256 --heads 8 --hidden-dim 512 \
  --batch-sizes 1,2 --block-counts 1,2 --cache-lengths 128,512
python3 benchmarks/benchmark_decoder_block_step.py \
  --features 512 --heads 8 --hidden-dim 1024 \
  --batch-sizes 1,2 --block-counts 1,2 --cache-lengths 128,512
```

## Что измеряется

| Сценарий | Задача и контроль качества |
| --- | --- |
| `benchmark_matmul.py` | `Tensor.matmul` для квадратных и типичных dense-layer матриц; входные Tensor создаются до таймера, сравнивается весь выход |
| `benchmark_conv2d.py` | Conv2D forward + backward на входах 28×28; сравниваются все выходы и градиенты |
| `benchmark_torch_kernels.py` | PyTorch float64 против U-Ray native: autograd forward/backward для GEMM, Conv1D и Conv2D; сверяются выход, loss и все градиенты |
| `benchmark_transformer.py` | Обучение и проверка Transformer на синтетической регрессии; проверяется снижение MSE на отложенных данных |
| `benchmark_cached_decode.py` | Python против native для incremental self-attention на нескольких длинах фиксированного KV-cache; проверяются выходы, показываются медиана и MAD |
| `benchmark_decoder_block_step.py` | Стек из 1/2/4 causal decoder blocks и batch 1/4; отдельно измеряются полный стек и фазы первого блока, сверяются выходы Python/native |
| `benchmark_mnist.py` | Один цикл обучения и оценки MLP на полных MNIST train/test |
| `benchmark_cnn.py` | Один цикл обучения и оценки CNN; по умолчанию 10 000 train/test примеров, `--full` использует весь набор |

В `benchmark_decoder_block_step.py` полный стек и фазы первого блока измеряются
независимо на одном cache. Из-за повторного прогрева и измерительного шума
времена фаз не обязаны точно складываться во время полного стека; benchmark
сверяет выходы и композицию одного блока, но не трактует разность как отдельное
измерение.

У MLP и CNN по умолчанию одна измеряемая итерация и нет дополнительного
прогрева: это полные циклы обучения, поэтому повторы дорогие. Для проверки
разброса укажите, например, `--iterations 3`.

## Правила сравнения

- NumPy ограничен одним потоком по умолчанию — как и нынешние native CPU-ядра.
  Для отдельного эксперимента число потоков можно задать до запуска, например
  `URAY_BENCH_NUMPY_THREADS=4`; такие результаты нельзя напрямую смешивать с
  однопоточными.
- Пары запусков идут вперемешку; порядок `numpy`/`native` псевдослучайный и
  воспроизводимый по `--seed`.
- В `benchmark_matmul.py` размеры задаются как `M×K×N`, например
  `--shapes 128x784x64,128x64x10`; создание входных Tensor не входит в
  замер. По умолчанию проверяются как квадратные матрицы, так и формы,
  типичные для полносвязных слоёв.
- Измеряемое время — медиана, разброс — MAD (медианное абсолютное отклонение).
  Для матричного умножения и Conv2D полные результаты проверяются на численную
  близость; ML-сценарии отдельно проверяют качество на test/held-out данных.
- `native/NumPy < 1` означает, что native быстрее в этом конкретном сценарии;
  `> 1` — что медленнее. Это не прогноз для другого процессора, числа потоков
  или размера задачи.

GitHub Actions запускает корректностные тесты, но не фиксирует время
бенчмарков: общие CI-машины и частотное масштабирование CPU делают такие
пороговые проверки шумными.

## Локальные performance-regression gates

`regression.py` запускает один и тот же небольшой набор workloads на backend
`python`, `native`, `numpy` или `gpu`: матричное умножение 64×64, Conv2D
forward/backward и MLP evaluation. Перед замером каждый backend сверяется с
результатом Python с численным допуском; ошибка значений завершает прогон с
кодом 1. Отчёт содержит медиану, MAD, параметры запуска и аппаратный/runtime
fingerprint.

Для сравнения времени создай отдельный baseline для конкретного backend на
этой же машине:

```bash
python3 benchmarks/regression.py --backend native --save .benchmarks/native.json
python3 benchmarks/regression.py --backend native --compare .benchmarks/native.json \
  --max-regression 0.20 --iterations 9 --warmups 2

python3 benchmarks/regression.py --backend numpy --save .benchmarks/numpy.json
python3 benchmarks/regression.py --backend numpy --compare .benchmarks/numpy.json

python3 benchmarks/regression.py --backend gpu --save .benchmarks/gpu.json
```

Baseline включает backend, ОС, модель CPU/GPU, версию Python и NumPy/CuPy.
Runner откажется сравнивать разные fingerprints и разные наборы cases. Если
любой workload замедлился более чем на 20% относительно baseline, команда
вернёт код 1. Задай `--max-regression`, чтобы выбрать другой порог. Сохраняй и
сравнивай baseline на одной машине и с теми же runtime-настройками; для
устойчивой оценки используй несколько прогревов и не менее пяти итераций.

При отсутствии CuPy/CUDA запрос `--backend gpu` печатает `SKIPPED`, указывает
активный CPU fallback и завершает процесс специальным кодом 77. Он никогда не
сохраняет CPU-результаты как GPU-baseline. В GitHub Actions выполняются только
короткие correctness smoke-прогоны native и NumPy CPU: скорость на
общедоступном runner не используется как порог регрессии. Реальный GPU
benchmark нужно запускать на CUDA-хосте.

## GPT-style сравнение с PyTorch

`benchmark_gpt_torch.py` сравнивает один train step pre-LayerNorm decoder block
с causal self-attention, FFN и LM head на CPU или CUDA. Шаг включает forward,
cross-entropy, backward и Adam. Перед замером harness сверяет logits и градиенты
входа и всех параметров с PyTorch; при несовпадении прогон останавливается.
U-Ray запускает native backend по умолчанию; для GPU укажи `--backend gpu`.
PyTorch использует тот же device и float64 по умолчанию, чтобы сравнение было
сопоставимо по точности. Для GPU `--torch-dtype float32` также переключает
U-Ray на float32; так можно измерить сопоставимый FP32-путь. CUDA stream U-Ray
и PyTorch синхронизируется до и
после каждого замеряемого шага, чтобы учесть асинхронное выполнение GPU.
Embedding batch и метки заранее преобразуются до таймера; стоимость подготовки
каждого backend выводится отдельно.
Опция `--torch-dtype float32` с `--backend gpu` проверяет GPU-путь U-Ray
float32 против PyTorch float32. На CPU флаг `--uray-float32-matmul` проверяет
встроенный float32 GEMM; остальные scalar/autograd операции там остаются double,
поэтому этот CPU-режим смешанной точности нельзя напрямую сравнивать с GPU FP32.
Это benchmark численного ядра, а не полного запуска `.ur`:
токенизация, embedding lookup, загрузка данных и GPU не входят в замер.

PyTorch нужен только для этого сравнения и не становится обязательной
зависимостью U-Ray. Установи его в benchmark-среду отдельно, затем запускай:

```bash
python3 benchmarks/benchmark_gpt_torch.py \
  --backend native --iterations 7 --warmups 2 \
  --json-out .benchmarks/gpt-cpu.json
```

Для T4/другого CUDA-устройства, где доступны PyTorch CUDA и optional CuPy:

```bash
python3 benchmarks/benchmark_gpt_torch.py \
  --backend gpu --iterations 7 --warmups 2 \
  --json-out .benchmarks/gpt-cuda.json
```

GPU-режим требует одновременно доступный CUDA backend U-Ray и CUDA device
PyTorch; benchmark завершится ошибкой, а не переключится незаметно на CPU.

По умолчанию используется форма batch=4, sequence=64, embed=64, 4 heads,
FFN=256, vocab=256. Главный показатель — медиана отношений U-Ray/PyTorch
внутри каждой чередующейся пары; отчёт сохраняет парные значения и отдельные
времена. MAD показывает разброс. Ratio меньше 1 означает, что U-Ray быстрее
только на этом workload и этой конфигурации. Сначала проверь корректность и
разброс; один замер не доказывает преимущество на всех GPT-моделях или
устройствах.

По умолчанию каждый замер сбрасывает веса и создаёт новый Adam state — это
сравнение первого шага. Для последовательного steady-state обучения используй
`--persistent-optimizer`: веса и моменты Adam сохраняются между warmup и
измеряемыми шагами. Результаты этих двух режимов не следует смешивать:

```bash
python3 benchmarks/benchmark_gpt_torch.py \
  --backend native --persistent-optimizer --iterations 7 --warmups 2
```

Для моделей, не помещающихся в память при одновременном хранении двух наборов
Adam moments, добавь `--sequential-backends`. Harness сначала полностью
измерит один backend, затем освободит его модель, градиенты и optimizer state
перед измерением второго. Он сообщает **отношение медиан**, а не парный ratio,
поскольку два backend запускаются раздельными сериями. Для контрольного
повтора поменяй порядок:

```bash
python3 benchmarks/benchmark_gpt_torch.py \
  --backend native --persistent-optimizer --sequential-backends \
  --sequential-order uray-first --iterations 7 --warmups 2
```

Повтори отдельно с `--sequential-order pytorch-first`; сравнивай медианы по
обоим порядкам и не трактуй unpaired ratio как попарное измерение. Этот режим
держит веса обоих моделей загруженными во время первой серии. Если сами модели
создают давление на память, используй отдельные процессы с `--measure-backend
uray` и `--measure-backend pytorch`; сравнивай их медианы и меняй порядок
запуска процессов в контрольном повторе.

Если нужен **попарный** замер при ограниченной памяти, но допустимо измерять
сброшенный first step, используй `--memory-efficient-pairs`. Он восстанавливает
начальные веса для каждой пары и очищает градиенты/Adam state перед запуском
второго backend; метрика остаётся парной, но это не steady-state обучения:

```bash
python3 benchmarks/benchmark_gpt_torch.py \
  --backend native --memory-efficient-pairs --iterations 7 --warmups 2
```

Если и эти режимы не помещаются в память, запусти backend’ы изолированно.
Каждый запуск сначала проверит численную корректность обоих моделей, затем
освободит модель, которую не измеряет:

```bash
python3 benchmarks/benchmark_gpt_torch.py \
  --backend native --persistent-optimizer --measure-backend uray \
  --iterations 7 --warmups 2 --json-out /tmp/uray.json
python3 benchmarks/benchmark_gpt_torch.py \
  --backend native --persistent-optimizer --measure-backend pytorch \
  --iterations 7 --warmups 2 --json-out /tmp/pytorch.json
```

Эти запуски не парные; вычисляй ratio по их медианам и повторяй в
противоположном порядке. `--torch-foreach off` может снизить временную память
PyTorch, но меняет реализацию его optimizer и должен быть указан в отчёте
отдельно от режима `auto`.

`benchmark_torch_kernels.py` сравнивает отдельные GEMM и Conv2D шаги
forward/backward с PyTorch float64. Данные создаются до таймера, backend-порядок
чередуется, выводятся медиана и MAD, а перед измерением проверяются полные
выходы, loss и градиенты. Это не сравнение полного обучения CNN или MLP:
архитектуры, optimizer и data loader в эти ядра не входят.

PyTorch нужен только для этих сравнений и не становится обязательной
зависимостью U-Ray. Скрипт принимает `--matmul-shapes MxKxN,...`,
`--conv-batch`, `--conv-size`, `--conv-channels`, `--iterations`,
`--conv-in-channels`, `--warmups` и `--torch-threads`.
