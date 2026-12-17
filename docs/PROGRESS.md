# Статус и подтверждённый прогресс U-Ray

Срез на 17 декабря 2026 года. Этот документ отделяет проверенные возможности и
измерения от гипотез, которые ещё не стали частью лучшей версии проекта.

## Текущая версия

- Ветка `main` содержит GPU-оптимизацию градиента output projection attention
  через GEMM; код проверен в commit `ab8b907`.
- GitHub Actions для этого commit завершился успешно:
  [run 50035608049](https://github.com/TechnoSwey/U-Ray/actions/runs/50035608049).
- Реальный T4 GPU smoke прошёл 3/3; GPT-style benchmark сверил logits и
  градиенты U-Ray с PyTorch в допуске для FP32 и FP64.
- Неподтверждённые оптимизации не включены в активный код.

## Возможности языка и ML

U-Ray — интерпретируемый язык с лексером, парсером, AST, собственным
интерпретатором, CLI/REPL, диагностикой и форматтером. Обязательные внешние
Python-зависимости не нужны; Python 3.10+.

ML-слой включает reverse-mode autodiff, оптимизаторы SGD/Momentum/Adam,
слои и обучение MLP/CNN/Transformer, а также расширенные архитектурные
примитивы: SSM, neural ODE, spiking LIF/STDP, differentiable memory и другие.
Встроенный C backend ускоряет выбранные CPU-операции. Необязательный GPU
backend через CuPy поддерживает ряд ML-графов, включая full-sequence
Transformer attention; конкретный оператор может ещё использовать CPU.
Подробные границы backend-совместимости описаны в
[`ML.md`](ML.md#необязательный-gpu-backend).

Локальная проверка для commit `ab8b907`: fast suite — 296 unit-тестов
(1 пропуск), 103 CLI-теста, 0 ошибок. GPU smoke на T4 — 3/3.

## T4 performance evidence

Оборудование: NVIDIA Tesla T4, CuPy 14.0.1, PyTorch 2.14.1+cu130,
однопоточный PyTorch benchmark. Все ratios ниже — paired
`U-Ray / PyTorch`: значение больше 1 означает, что в этом измерении U-Ray
медленнее PyTorch. Замеры относятся только к одному GPT-style train step с
указанными размерами, не к полному запуску языковой модели или любому
возможному workload.

| Профиль | dtype | Медиана U-Ray до → после | Paired ratio до → после |
| --- | --- | ---: | ---: |
| B1 / S16 / E32 / H4 / FF64 / V128 | FP32 | 6,259 → 6,061 мс (−3,2%) | 1,814× → 1,789× |
| B1 / S16 / E32 / H4 / FF64 / V128 | FP64 | 5,680 → 5,655 мс (−0,4%) | 1,432× → 1,389× |
| B2 / S64 / E128 / H4 / FF512 / V2048 | FP32 | 7,476 → 7,202 мс (−3,7%) | 1,983× → 1,990× |
| B2 / S64 / E128 / H4 / FF512 / V2048 | FP64 | 12,533 → 12,470 мс (−0,5%) | 1,156× → 1,152× |

«До» — baseline `47e70b4`, «после» — GPU GEMM change `ab8b907`; значения
получены из трёх чередующихся прогонов каждого варианта. Измерения показывают
небольшое снижение абсолютного времени U-Ray, но paired ratio почти не
улучшился на крупном FP32-профиле. Поэтому проект не заявляет, что GPU backend
быстрее PyTorch: в этих профилях ratio остаётся выше 1.

На T4 также был отдельно измерен крупный FP32 train step с синхронизацией
между фазами: forward+loss — 2,844 мс (40,8%), backward — 2,653 мс (38,0%),
Adam — 1,476 мс (21,2%). Это инструментированный профиль, полезный для
определения долей фаз; из-за дополнительной синхронизации его абсолютное
время не следует напрямую сравнивать с обычным benchmark.

## Как воспроизводить

На CUDA-хосте с CuPy и PyTorch:

```bash
python3 tests/test_gpu_smoke.py -v
python3 benchmarks/benchmark_gpt_torch.py \
  --backend gpu --batch-size 2 --sequence-length 64 \
  --embed-dim 128 --heads 4 --hidden-dim 512 --vocab-size 2048 \
  --iterations 7 --warmups 2 --torch-threads 1 --torch-dtype float32
```

Для сравнения изменений запускай варианты вперемешку на одном устройстве и
сохраняй одинаковые параметры, dtype, прогрев и число итераций. Проверяй
correctness до интерпретации времени. CUDA-бенчмарки не запускаются как
performance gate в общей CPU CI.

## Очередь возможностей

Скоростной ориентир `U-Ray / PyTorch ≤ 1,00` отложен. Текущий приоритет —
добавить и проверить возможности обучения из списка пользователя; новые
скоростные эксперименты не являются критерием этой работы.

| Возможность | Приоритет | Состояние |
| --- | --- | --- |
| Проверенный BPE tokenizer | Критический | byte-level BPE; round-trip Unicode, deterministic merges и проверка повреждённой merge-таблицы тестируются |
| Gradient clipping | Высокий | Есть global L2 clipping и backend-тесты |
| Gradient accumulation | Высокий | Есть усреднение microbatch и обработка неполного окна |
| Полное сохранение состояния Adam | Критический | Checkpoint модели, моментов и resume проверяются для Python/native; AdamW сохраняет также тип и weight decay |
| AdamW | Высокий | Добавлен decoupled decay в `nn.train_layers`, checkpoint и resume; Python/native тесты |
| CUDA Transformer Forward | Критический | GPU forward для self/cross-attention; T4 smoke пройден на основной ветке |
| CUDA Transformer Backward | Критический | GPU backward; T4 benchmark сверял logits и градиенты с PyTorch |
| Mixed Precision BF16/FP16 | Высокий | Добавлен CUDA matmul autocast с FP32 master weights/Adam state и loss scaling для FP16; FP16 smoke прошёл на T4, BF16 пропущен из-за compute capability |
| Gradient Checkpointing | Средний | Добавлен recompute whole-model в backward; тест сравнивает обновления с обычным обучением; текущие ограничения документированы |
| GPT Training Pipeline | Критический | Добавлен учебный end-to-end pipeline с corpus, BPE, splits, validation, AdamW checkpoint и generation |
| Streaming Dataset | — | Добавлен построчный UTF-8 causal loader с train/validation split, пакетной тренировкой и stream evaluation |

Проверки AdamW, FP16 mixed precision и CUDA Transformer прошли в Colab на
Tesla T4; BF16-тест ожидаемо пропущен, так как T4 не поддерживает compute
capability 8.0+. FP16-smoke ранее обнаружил KeyError для свежего Adam state;
валидация теперь пропускает ещё не созданные ленивые moments, и smoke прошёл.
Ранее исследовавшийся вариант Adam через
`ElementwiseKernel(out=...)` остановлен:
CuPy `ElementwiseKernel` не принимает аргумент `out`; он не входит в код.

Проверка feature branch: fast suite прошёл (311 Python-тестов, 1 пропуск;
105 CLI-тестов). Отдельный GPU smoke прошёл (6 тестов, 1 ожидаемый BF16
пропуск). GPT benchmark на T4, batch=2/sequence=64/embed=128/FFN=512/vocab=2048:
U-Ray/PyTorch=1,578x для float32 и 1,154x для float64; logits и градиенты
сошлись в пределах tolerance. Цель скорости ≤1,00 остаётся отложенной.
