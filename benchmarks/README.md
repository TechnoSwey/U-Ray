# U-Ray vs NumPy: воспроизводимые бенчмарки

Этот набор сравнивает встроенный `native` backend U-Ray с NumPy на одной
машине и на одинаковых входных данных. Он измеряет отдельные численные ядра
и полноценные ML-процессы; результаты разных задач нельзя сводить к заявлению
«U-Ray быстрее NumPy вообще».

## Запуск

Из корня репозитория:

```bash
python3 benchmarks/benchmark_matmul.py
python3 benchmarks/benchmark_conv2d.py
python3 benchmarks/benchmark_transformer.py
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

## Что измеряется

| Сценарий | Задача и контроль качества |
| --- | --- |
| `benchmark_matmul.py` | `Tensor.matmul` для квадратных и типичных dense-layer матриц; входные Tensor создаются до таймера, сравнивается весь выход |
| `benchmark_conv2d.py` | Conv2D forward + backward на входах 28×28; сравниваются все выходы и градиенты |
| `benchmark_transformer.py` | Обучение и проверка Transformer на синтетической регрессии; проверяется снижение MSE на отложенных данных |
| `benchmark_mnist.py` | Один цикл обучения и оценки MLP на полных MNIST train/test |
| `benchmark_cnn.py` | Один цикл обучения и оценки CNN; по умолчанию 10 000 train/test примеров, `--full` использует весь набор |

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

`benchmark_gpt_torch.py` сравнивает один CPU train step для pre-LayerNorm
decoder block с causal self-attention, FFN и LM head. Шаг включает forward,
cross-entropy, backward и Adam. Перед замером harness сверяет logits и градиенты
входа и всех параметров с PyTorch; при несовпадении прогон останавливается.
U-Ray запускает native backend по умолчанию, PyTorch — CPU float32 с одним
потоком. U-Ray использует Python float/native double. Это benchmark численного
ядра, а не полного запуска `.ur`: токенизация, embedding lookup, загрузка
данных и GPU не входят в замер.

PyTorch нужен только для этого сравнения и не становится обязательной
зависимостью U-Ray. Установи его в benchmark-среду отдельно, затем запускай:

```bash
python3 benchmarks/benchmark_gpt_torch.py \
  --backend native --iterations 7 --warmups 2 \
  --json-out .benchmarks/gpt-cpu.json
```

По умолчанию используется форма batch=4, sequence=64, embed=64, 4 heads,
FFN=256, vocab=256. Главный показатель — медиана отношений U-Ray/PyTorch
внутри каждой чередующейся пары; отчёт сохраняет парные значения и отдельные
времена. MAD показывает разброс. Ratio меньше 1 означает, что U-Ray быстрее
только на этом workload и этой конфигурации. Сначала проверь корректность и
разброс; один замер не доказывает преимущество на всех GPT-моделях или
устройствах.
