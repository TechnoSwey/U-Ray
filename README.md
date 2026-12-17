<div align="center">

<img src="assets/uray-mark.svg" alt="U-Ray mark" width="92">

<h1>U-Ray</h1>

### Свой язык программирования — от первых циклов до обучения нейросетей

Интерпретируемый язык с собственным синтаксисом, понятной семантикой и встроенными инструментами для ML.

<p>
  <a href="https://github.com/TechnoSwey/U-Ray/actions/workflows/ci.yml"><img src="https://github.com/TechnoSwey/U-Ray/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Dependencies-none-16A085?style=flat-square" alt="No required dependencies">
  <img src="https://img.shields.io/badge/License-MIT-7C3AED?style=flat-square" alt="MIT License">
</p>

<a href="#быстрый-старт">Быстрый старт</a> · <a href="#возможности">Возможности</a> · <a href="#текущий-прогресс">Текущий прогресс</a> · <a href="#примеры">Примеры</a> · <a href="#документация">Документация</a> · <a href="#бенчмарки">Бенчмарки</a> · <a href="#тесты">Тесты</a>

</div>

---

U-Ray — компактный скриптовый язык, в котором можно изучать устройство интерпретатора и экспериментировать с нейросетями без обязательных сторонних библиотек.

```uray
func factorial(n) {
    if n <= 1 {
        return 1
    }
    return n * factorial(n - 1)
}

for i in range(1, 6) {
    print(i, "! =", factorial(i))
}
```

## Быстрый старт

Нужен Python 3.10 или новее. Обязательные внешние зависимости не требуются.

```bash
git clone https://github.com/TechnoSwey/U-Ray.git
cd U-Ray
./install.sh
./uray examples/save_load.ur
```

Без установки запускай файл через Python:

```bash
python3 main.py examples/save_load.ur
```

Интерактивный режим и CLI:

```bash
./uray --help
./uray --version
./uray --repl
./uray doctor
./uray doctor --json
./uray gpu active examples/mnist.ur
./uray gpu off examples/mnist.ur
./uray examples/numpy_backend.ur --backend=numpy
./uray examples/mnist.ur --backend=native
./uray examples/mnist.ur --backend=gpu
./uray examples/mnist_cnn.ur --backend=native
./uray examples/tabular_classification.ur
./uray check examples/mlp_xor.ur
./uray profile examples/transformer_sequence.ur --backend=native
./uray fmt examples/mlp_xor.ur
./uray fmt --write examples/mlp_xor.ur
```

Без имени файла `uray` тоже открывает REPL. Стандартный `python` backend не
требует сторонних библиотек. `--backend=native` использует встроенные C-ядра
для обучения, оценки и предсказания MLP, а также `matmul`, grouped/depthwise
Conv2D, ReLU и
pooling в CNN/autodiff-моделях. Conv1D/3D, ConvTranspose1D/2D/3D,
AvgPool1D/2D/3D,
MaxPool1D/2D/3D, nearest 1D/2D/3D upsampling, bilinear 2D/trilinear 3D resize и graph message passing доступны как дифференцируемые операции:
Conv1D, Conv3D, ConvTranspose1D/2D/3D и pooling
используют встроенные C forward/backward kernels, а graph message passing
собирается из gather/scatter и linear слоёв.
Native backend не импортирует NumPy и не зависит от сторонних ML-библиотек.
При первом запуске ядро собирается системным C-компилятором (`cc`, `clang`
или `gcc`) и кэшируется во временном
каталоге; на Windows нативная сборка пока не поддерживается.
`--backend=numpy` остаётся необязательным вариантом.
`nn.load_mnist("data/mnist", true)` скачивает
недостающие стандартные архивы, проверяет IDX-структуру и возвращает train/test
без разворачивания всех изображений в Python-списки. `nn.load_csv(...)`
загружает числовые признаки из CSV, воспроизводимо делит данные на train/test,
по запросу нормализует их и кодирует категориальные метки one-hot. Примеры
`mnist.ur`, `mnist_cnn.ur` и `tabular_classification.ur` показывают загрузку,
обучение и оценку моделей.
`--backend=gpu` использует необязательный CUDA-бэкенд через CuPy, если
установлены совместимые CUDA-драйверы и доступна видеокарта; иначе U-Ray
сообщит о недоступности GPU и продолжит на CPU. GPU выключен по умолчанию.
GPU ускоряет поддерживаемые операции MLP, CNN и full-sequence Transformer
encoder/decoder, включая self- и cross-attention в обучении. Это не означает,
что все GPU-операции уже реализованы: decoder-only и encoder-decoder
KV-cache attention, greedy/top-k/top-p sampling и ранжирование beam-кандидатов
работают на GPU, но Python управляет циклом генерации и переносит выбранные
token IDs на каждом шаге. Полный список сценариев и ограничений см. в
[`docs/ML.md`](docs/ML.md).
Для GPU можно выбрать `--gpu-dtype=float32` или `--gpu-dtype=float64`
(по умолчанию). Float32 быстрее на многих GPU, но имеет меньшую точность;
сравнивай его с float32 PyTorch и проверяй погрешность на своей задаче.
`uray gpu active FILE --dtype float32` включает GPU в режиме float32 только
для этого запуска; `uray gpu off FILE` явно выбирает CPU. Без файла обе команды
открывают REPL в выбранном режиме. Обычные запуски остаются CPU-запусками.
В интерактивном режиме Tab дополняет имена переменных, встроенные функции,
модули и поля структур на платформах с Python `readline`.
`nn.dataloader(X, Y, batch_size[, shuffle[, seed[, drop_last]]])` потоково
выдаёт мини-батчи, не создавая копию всего набора; его можно передать напрямую
в `nn.train` / `nn.evaluate` или обходить циклом `for`.

## Возможности

| Язык | Математика | Машинное обучение |
| --- | --- | --- |
| Функции, рекурсия, условия и циклы | Встроенные `math` и `linalg` | `nn`: autodiff, MLP, CNN, Transformer, SSM, Neural ODE, LIF/STDP и differentiable memory |
| Списки, словари, кортежи и строки | Python по умолчанию, native C и NumPy по выбору | Dense-, сверточные и residual-блоки |
| Деструктуризация структур в `match` | Self-attention с causal-маской | BatchNorm, LayerNorm, Dropout и Adam |
| REPL с Tab-дополнением и CLI | `uray fmt` для единого стиля | Предварительная проверка размерностей ML |
| Сохранение и загрузка моделей | Без обязательных зависимостей | Подсветка для VS Code и Termux |

`uray fmt file.ur` печатает отформатированный код; для записи используй
`uray fmt --write file.ur`, а `uray fmt --check file.ur` подходит для CI.
Перед выполнением файла U-Ray проверяет известные размерности. Команда
`uray check file.ur` запускает эту проверку без исполнения программы.
`uray profile file.ur --backend=native` запускает программу и выводит время
вызовов `nn.*`; `--format=json` выдаёт те же данные для автоматической обработки.

Расширение VS Code доступно локально в
[`vscode/uray-language`](vscode/uray-language/README.md); публикации в
Marketplace пока нет. Настройки подсветки для Termux (`nano`, Vim, Neovim и `micro`)
описаны в [`termux/README.md`](termux/README.md). Встроенная Tab-подсказка
работает в REPL на платформах с модулем `readline`; Jupyter kernel в этот
релиз не входит.

Файл модели `.pt` экспортируется при отдельно установленном PyTorch
(`python3 -m pip install torch`). Экспорт содержит параметры и описание
архитектуры; обучение и импорт PyTorch-моделей в U-Ray не входят в этот формат.

## Текущий прогресс

U-Ray включает собственный интерпретатор, autodiff/ML-модули, встроенный C
backend и необязательный CuPy/CUDA backend. GPU-путь проверен на реальном
Tesla T4; результаты относятся к конкретным формам и dtype, а не означают,
что U-Ray быстрее PyTorch в целом. В последнем проверенном GPT-style профиле
U-Ray всё ещё медленнее PyTorch: paired ratio около 1,99× в FP32 и 1,15× в
FP64. Подробные профили, точность и ограничения собраны в
[`docs/PROGRESS.md`](docs/PROGRESS.md).

Отдельная ветка [`u-gpt-125m`](https://github.com/TechnoSwey/U-Ray/tree/u-gpt-125m)
готовит эксперимент U-GPT примерно на 126 млн параметров. Модель и pipeline
пока не обучались на корпусе; конфигурация, подготовка Russian-PD и запуск
через Colab описаны в [`docs/U_GPT.md`](docs/U_GPT.md).

## От исходника до результата

```mermaid
flowchart LR
    A["Файл .ur"] --> B["Лексер<br/>lexer.py"]
    B --> C["Парсер<br/>parser.py"]
    C --> D["AST<br/>ast_nodes.py"]
    D --> E["Интерпретатор<br/>interpreter.py"]
    E --> F["Модули<br/>math · linalg · nn"]
```

## Пример: нейросеть XOR

Создай MLP, обучи на четырёх точках и проверь результат:

```uray
import nn

X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
Y = [[0.0], [1.0], [1.0], [0.0]]

model = nn.mlp([2, 4, 1], "sigmoid")
history = nn.train(model, X, Y, 2000, 0.5, 4, "mse", "sgd")
metrics = nn.evaluate(model, X, Y, "mse")
print("loss:", metrics[0])
print("accuracy:", metrics[1])
```

## Примеры

В репозитории есть запускаемые ML-примеры:

| Программа | Что показывает |
| --- | --- |
| [`ML/`](ML/README.md) | Каталог обучаемых моделей U-Ray со скриптами и готовыми весами — от перцептрона до модели примерно на миллион параметров; каждая проходит порог 97% на отдельной тестовой выборке |
| [`save_load.ur`](examples/save_load.ur) | Обучение XOR, сохранение модели в JSON и загрузка для предсказаний |
| [`train_batch_example.ur`](examples/train_batch_example.ur) | Синтетические данные, MLP и пакетное обучение с Adam |
| [`mnist.ur`](examples/mnist.ur) | Загружает полный MNIST, обучает классификатор, оценивает его и сохраняет модель |
| [`mnist_cnn.ur`](examples/mnist_cnn.ur) | Обучает CNN через общий autodiff и встроенные native-ядра без NumPy |
| [`conv1d_sequence.ur`](examples/conv1d_sequence.ur) | Обучает channels-first Conv1D на синтетической последовательности |
| [`graph_message_passing.ur`](examples/graph_message_passing.ur) | Обучает graph-convolution слой без сторонних ML-библиотек |
| [`tabular_classification.ur`](examples/tabular_classification.ur) | Загружает CSV и обучает классификатор с train/test оценкой |
| [`residual_regularization.ur`](examples/residual_regularization.ur) | Показывает BatchNorm, Dropout и обучаемую residual-ветвь |
| [`transformer_sequence.ur`](examples/transformer_sequence.ur) | Обучает Transformer-блок с multi-head causal self-attention |
| [`gpt_training_pipeline.ur`](examples/gpt_training_pipeline.ur) | Полный учебный цикл: byte-BPE, train/validation windows, causal Transformer, AdamW, checkpoint и генерация |
| [`gpt_streaming_training.ur`](examples/gpt_streaming_training.ur) | Потоково читает causal windows из UTF-8 файла, обучает Transformer с AdamW и оценивает validation |
| [`u_gpt_125m.ur`](examples/u_gpt_125m.ur) | Экспериментальный causal decoder на ~126M параметров с FP16, gradient checkpointing и бинарным AdamW checkpoint |
| [`U-GPT Colab notebook`](notebooks/U-GPT-125M-Colab.ipynb) | Подготовка Russian-PD и запуск/возобновление обучения в Google Colab |
| [`progress.ur`](examples/progress.ur) | Показывает прогресс обучения и текущий loss после каждой эпохи |

[Каталог примеров и команды запуска →](examples/README.md)

## Документация

| Раздел | Содержание |
| --- | --- |
| [Язык](docs/LANGUAGE.md) | Синтаксис, типы, операторы, функции и семантика |
| [ML-модуль](docs/ML.md) | `math`, `linalg`, `nn`, оптимизаторы и рецепты обучения |
| [U-GPT](docs/U_GPT.md) | Конфигурация 125M, Russian-PD, подготовка токенизатора, Colab и статус обучения |
| [Прогресс](docs/PROGRESS.md) | Подтверждённое покрытие, T4-бенчмарки и следующие задачи |
| [Архитектура](docs/ARCHITECTURE.md) | Устройство интерпретатора и точки расширения |
| [Инструменты](docs/TOOLS.md) | VS Code, REPL, formatter и статическая проверка |

## Бенчмарки

Для честного сравнения `native` backend с NumPy на одной машине запусти набор:

```bash
python3 benchmarks/benchmark_matmul.py
python3 benchmarks/benchmark_conv2d.py
python3 benchmarks/benchmark_transformer.py
python3 examples/download_mnist.py
python3 benchmarks/benchmark_mnist.py --data-dir examples/data/mnist --epochs 1
python3 benchmarks/benchmark_cnn.py --data-dir examples/data/mnist
python3 benchmarks/regression.py --backend native --iterations 9
python3 benchmarks/benchmark_gpt_torch.py --backend native
```

NumPy нужен только для контрольных замеров; запуск моделей через
`--backend=native` от него не зависит. Замеры прогревают backend, чередуют
порядок NumPy/native и выводят медиану с разбросом. По умолчанию NumPy
ограничен одним потоком; результаты зависят от процессора, компилятора и
размера задачи, поэтому сравнивай запуски на одной машине. Описание сценариев,
настроек и ограничений — в [`benchmarks/README.md`](benchmarks/README.md).
GPT-style benchmark требует отдельно установленный PyTorch и сравнивает
одиночный train step decoder block на CPU или CUDA (`--backend gpu`);
PyTorch и optional CuPy не становятся обязательными зависимостями U-Ray.
Для performance-regression gate сохрани и сравни baseline на одной машине:
`python3 benchmarks/regression.py --backend native --save .benchmarks/native.json`,
затем повтори команду с `--compare .benchmarks/native.json`. Для CUDA используй
`--backend gpu`; без доступного устройства прогон будет явно помечен как
skipped, а не как CPU-замер.

Проверки классификации требуют не менее 90% точности на тестовой выборке.
Transformer решает регрессионную задачу, поэтому для него измеряется снижение
MSE на независимой выборке, а не accuracy. Бенчмарки не объявляют общий
«победный» результат: `native/NumPy < 1` означает преимущество native только
в конкретном измеренном сценарии.

## Тесты

```bash
./run_tests.sh        # полный набор
./run_tests.sh --fast # быстрый набор без ml_*
```

Каждый push проверяется GitHub Actions — [последний запуск CI](https://github.com/TechnoSwey/U-Ray/actions/workflows/ci.yml).

## Лицензия

[MIT](LICENSE).

<div align="center">
  <sub>Сделано, чтобы разбирать язык по слоям — и проверять идеи на практике.</sub>
</div>
