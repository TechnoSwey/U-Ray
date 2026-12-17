# Примеры U-Ray

Здесь собраны запускаемые программы, которые показывают работу языка и ML-модуля.

Запускай команды из корня репозитория после [установки](../README.md#быстрый-старт).
Для моделей с полным циклом обучения и порогом точности 97% смотри
[каталог ML-моделей](../ML/README.md).

| Файл | Что показывает | Запуск |
| --- | --- | --- |
| [`save_load.ur`](save_load.ur) | Обучает XOR, сохраняет модель в JSON и загружает её для предсказаний | `./uray examples/save_load.ur` |
| [`train_batch_example.ur`](train_batch_example.ur) | Создаёт синтетические данные, обучает MLP батчами с Adam и выводит метрики | `./uray examples/train_batch_example.ur` |
| [`mnist.ur`](mnist.ur) | Загружает исходные IDX-архивы, обучает MLP-классификатор цифр без NumPy, оценивает его и сохраняет модель | `python3 examples/download_mnist.py && ./uray examples/mnist.ur --backend=native` |
| [`mnist_cnn.ur`](mnist_cnn.ur) | Обучает сверточную MNIST-модель с native Conv2D, pooling и dense-слоями без NumPy | `python3 examples/download_mnist.py && ./uray examples/mnist_cnn.ur --backend=native` |
| [`conv1d_sequence.ur`](conv1d_sequence.ur) | Обучает Conv1D на синтетической последовательности без внешних ML-зависимостей | `./uray examples/conv1d_sequence.ur --backend=native` |
| [`grouped_conv2d.ur`](grouped_conv2d.ur) | Показывает grouped/depthwise Conv2D на встроенном native backend | `./uray examples/grouped_conv2d.ur --backend=native` |
| [`conv3d_volume.ur`](conv3d_volume.ur) | Выполняет 3D-свёртку над NCDHW-объёмом без NumPy | `./uray examples/conv3d_volume.ur --backend=native` |
| [`pooling3d_volume.ur`](pooling3d_volume.ur) | Объединяет MaxPool3D и AvgPool3D с native forward/backward | `./uray examples/pooling3d_volume.ur --backend=native` |
| [`conv_transpose2d.ur`](conv_transpose2d.ur) | Увеличивает spatial-размеры feature map через ConvTranspose2D без NumPy | `./uray examples/conv_transpose2d.ur --backend=native` |
| [`conv_transpose1d.ur`](conv_transpose1d.ur) | Увеличивает длину sequence через ConvTranspose1D без NumPy | `./uray examples/conv_transpose1d.ur --backend=native` |
| [`conv_transpose3d.ur`](conv_transpose3d.ur) | Увеличивает spatial-размеры volume через ConvTranspose3D без NumPy | `./uray examples/conv_transpose3d.ur --backend=native` |
| [`upsample_nearest2d.ur`](upsample_nearest2d.ur) | Nearest-neighbor upsampling для U-Net decoder без NumPy | `./uray examples/upsample_nearest2d.ur --backend=native` |
| [`upsample_nearest1d.ur`](upsample_nearest1d.ur) | Nearest-neighbor upsampling sequence без NumPy | `./uray examples/upsample_nearest1d.ur --backend=native` |
| [`upsample_nearest3d.ur`](upsample_nearest3d.ur) | Nearest-neighbor upsampling volume без NumPy | `./uray examples/upsample_nearest3d.ur --backend=native` |
| [`upsample_bilinear2d.ur`](upsample_bilinear2d.ur) | Bilinear resize 2D feature map без NumPy | `./uray examples/upsample_bilinear2d.ur --backend=native` |
| [`upsample_trilinear3d.ur`](upsample_trilinear3d.ur) | Trilinear resize 3D volume без NumPy | `./uray examples/upsample_trilinear3d.ur --backend=native` |
| [`vae_reparameterization.ur`](vae_reparameterization.ur) | Reparameterization trick и KL loss для VAE | `./uray examples/vae_reparameterization.ur` |
| [`vae_train.ur`](vae_train.ur) | Минимальный обучаемый VAE без NumPy | `./uray examples/vae_train.ur --backend=native` |
| [`diffusion_forward.ur`](diffusion_forward.ur) | DDPM forward noising и один differentiable reverse step | `./uray examples/diffusion_forward.ur` |
| [`diffusion_train.ur`](diffusion_train.ur) | Обучает epsilon-предиктор и запускает tiny DDPM sampler без ML-зависимостей | `./uray examples/diffusion_train.ur --backend=native` |
| [`rbf_features.ur`](rbf_features.ur) | Дифференцируемые Gaussian RBF-признаки и градиенты центров | `./uray examples/rbf_features.ur --backend=native` |
| [`rbf_xor.ur`](rbf_xor.ur) | Обучает целиком RBF-сеть на XOR без сторонних ML-библиотек | `./uray examples/rbf_xor.ur --backend=native` |
| [`som_train.ur`](som_train.ur) | Обучает небольшой Self-Organizing Map без ML-зависимостей | `./uray examples/som_train.ur` |
| [`pnn_classify.ur`](pnn_classify.ur) | Классифицирует по Gaussian Parzen-kernel без внешних ML-пакетов | `./uray examples/pnn_classify.ur` |
| [`gng_train.ur`](gng_train.ur) | Обучает Growing Neural Gas: адаптирует граф и вставляет узел по ошибке | `./uray examples/gng_train.ur` |
| [`elm_xor.ur`](elm_xor.ur) | Обучает Extreme Learning Machine с tanh-hidden слоем и ridge solve | `./uray examples/elm_xor.ur` |
| [`art1_cluster.ur`](art1_cluster.ur) | Кластеризует бинарные образцы через Adaptive Resonance Theory 1 | `./uray examples/art1_cluster.ur` |
| [`hopfield_recall.ur`](hopfield_recall.ur) | Восстанавливает зашумлённый bipolar pattern и показывает энергию сети | `./uray examples/hopfield_recall.ur` |
| [`affine_coupling.ur`](affine_coupling.ur) | Проверяет обратимость affine coupling и Jacobian log-determinant | `./uray examples/affine_coupling.ur` |
| [`flow_train.ur`](flow_train.ur) | Обучает trainable affine flows по Gaussian log-likelihood и inverse-sample | `./uray examples/flow_train.ur` |
| [`realnvp_train.ur`](realnvp_train.ur) | Обучает conditioned RealNVP-style couplings и декодирует base sample | `./uray examples/realnvp_train.ur` |
| [`maf_train.ur`](maf_train.ur) | Обучает autoregressive flow с causal mask и проверяет inverse sampling | `./uray examples/maf_train.ur` |
| [`glow_mix_train.ur`](glow_mix_train.ur) | Обучает invertible Glow-style vector mixing по log-likelihood | `./uray examples/glow_mix_train.ur` |
| [`actnorm_train.ur`](actnorm_train.ur) | Инициализирует и обучает ActNorm, затем декодирует base sample | `./uray examples/actnorm_train.ur` |
| [`glow_spatial_train.ur`](glow_spatial_train.ur) | Обучает spatial flow со squeeze, ActNorm, coupling и factor-out | `./uray examples/glow_spatial_train.ur` |
| [`glow_multilevel_train.ur`](glow_multilevel_train.ur) | Обучает двухуровневый Glow-like flow на изображениях 4×4 и генерирует образец | `./uray examples/glow_multilevel_train.ur` |
| [`glow_conv_coupling.ur`](glow_conv_coupling.ur) | Обучает двухслойный Conv2D affine conditioner и проверяет inverse roundtrip | `./uray examples/glow_conv_coupling.ur` |
| [`memory_network.ur`](memory_network.ur) | Обучает query для differentiable content-addressable read/write | `./uray examples/memory_network.ur` |
| [`memory_temporal_links.ur`](memory_temporal_links.ur) | Обновляет NTM links, читает в обе стороны и смешивает read modes | `./uray examples/memory_temporal_links.ur` |
| [`memory_allocation.ur`](memory_allocation.ur) | Обновляет usage и выбирает наименее занятые слоты памяти | `./uray examples/memory_allocation.ur` |
| [`spiking_lif.ur`](spiking_lif.ur) | Обучает двухнейронный recurrent LIF layer через BPTT | `./uray examples/spiking_lif.ur` |
| [`spiking_stdp.ur`](spiking_stdp.ur) | Обновляет синапсы по pre/post traces и reward-модуляции | `./uray examples/spiking_stdp.ur` |
| [`ssm_scan.ur`](ssm_scan.ur) | Обучает diagonal state-space sequence model через BPTT | `./uray examples/ssm_scan.ur` |
| [`ssm_associative_scan.ur`](ssm_associative_scan.ur) | Обучает diagonal SSM через associative prefix scan | `./uray examples/ssm_associative_scan.ur` |
| [`selective_ssm.ur`](selective_ssm.ur) | Обучает input-selective SSM с BPTT | `./uray examples/selective_ssm.ur` |
| [`ssm_linear_scan.ur`](ssm_linear_scan.ur) | Обучает SSM с полной dense transition matrix | `./uray examples/ssm_linear_scan.ur` |
| [`neural_ode_rk4.ur`](neural_ode_rk4.ur) | Обучает tanh-vector field через fixed-step RK4 | `./uray examples/neural_ode_rk4.ur` |
| [`rotary_embedding.ur`](rotary_embedding.ur) | Применяет RoPE к Q/K и включает RoPE в causal self-attention | `./uray examples/rotary_embedding.ur` |
| [`transformer_variable_decode.ur`](transformer_variable_decode.ur) | Декодирует batch с независимыми active masks и KV-cache длинами | `./uray examples/transformer_variable_decode.ur` |
| [`transformer_generate_greedy.ur`](transformer_generate_greedy.ur) | Генерирует greedy tokens для batch prompt разной длины с остановкой по EOS | `./uray examples/transformer_generate_greedy.ur` |
| [`transformer_generate_sampling.ur`](transformer_generate_sampling.ur) | Применяет temperature, top-k и top-p sampling с фиксированным seed | `./uray examples/transformer_generate_sampling.ur` |
| [`transformer_generate_beam.ur`](transformer_generate_beam.ur) | Beam search с EOS, length penalty и копированием KV-cache ветвей | `./uray examples/transformer_generate_beam.ur` |
| [`llm_training_primitives.ur`](llm_training_primitives.ur) | Byte-level BPE, gradient accumulation/clipping и возобновляемый Adam checkpoint | `./uray examples/llm_training_primitives.ur` |
| [`gpt_training_pipeline.ur`](gpt_training_pipeline.ur) | Читает текст, делит токены без утечки между train/validation, обучает causal Transformer с AdamW, оценивает, сохраняет checkpoint и генерирует токены | `./uray examples/gpt_training_pipeline.ur` |
| [`gpt_streaming_training.ur`](gpt_streaming_training.ur) | Потоково читает текстовые строки и формирует causal batches; обучает и оценивает Transformer без материализации всех окон | `./uray examples/gpt_streaming_training.ur` |
| [`encoder_decoder_variable_decode.ur`](encoder_decoder_variable_decode.ur) | Пауза/продолжение строк batch без сдвига self-cache или позиции | `./uray examples/encoder_decoder_variable_decode.ur` |
| [`rbm_meanfield.ur`](rbm_meanfield.ur) | Обновляет Bernoulli RBM mean-field CD-1 шагами без RNG/зависимостей | `./uray examples/rbm_meanfield.ur` |
| [`rbm_train.ur`](rbm_train.ur) | Обучает Bernoulli RBM stochastic CD-1 с seeded Gibbs sampling | `./uray examples/rbm_train.ur` |
| [`tabular_classification.ur`](tabular_classification.ur) | Читает CSV, делит данные на train/test, нормализует признаки и обучает классификатор | `./uray examples/tabular_classification.ur` |
| [`residual_regularization.ur`](residual_regularization.ur) | Обучает классификатор с BatchNorm, Dropout и residual-ветвью | `./uray examples/residual_regularization.ur` |
| [`transformer_sequence.ur`](transformer_sequence.ur) | Обучает последовательностную модель с Transformer-блоком и causal attention | `./uray examples/transformer_sequence.ur` |
| [`embedding_transformer.ur`](embedding_transformer.ur) | Обучает Transformer на token IDs с embeddings и sinusoidal positional encoding | `./uray examples/embedding_transformer.ur --backend=native` |
| [`recurrent_sequence.ur`](recurrent_sequence.ur) | Обучает двухслойный bidirectional GRU с dropout и маскированием переменных длин | `./uray examples/recurrent_sequence.ur --backend=native` |
| [`cross_attention.ur`](cross_attention.ur) | Выполняет и обучает один decoder cross-attention шаг с padding masks | `./uray examples/cross_attention.ur --backend=native` |
| [`cross_attention_training.ur`](cross_attention_training.ur) | Обучает query/context-модель с раздельными key/query masks | `./uray examples/cross_attention_training.ur` |
| [`graph_message_passing.ur`](graph_message_passing.ur) | Обучает переиспользуемый message-passing слой через встроенные graph-примитивы | `./uray examples/graph_message_passing.ur --backend=native` |
| [`transformer_kv_cache.ur`](transformer_kv_cache.ur) | Показывает incremental inference со stacked causal decoder и отдельными K/V-cache | `./uray examples/transformer_kv_cache.ur` |
| [`encoder_decoder_cache.ur`](encoder_decoder_cache.ur) | Пошагово декодирует с encoder context и отдельным self-attention cache на блок | `./uray examples/encoder_decoder_cache.ur` |
| [`progress.ur`](progress.ur) | Показывает прогресс обучения и текущий loss по эпохам | `./uray examples/progress.ur` |
| [`match_struct.ur`](match_struct.ur) | Деструктурирует вложенные структуры в `match` | `./uray examples/match_struct.ur` |
| [`numpy_backend.ur`](numpy_backend.ur) | Считает матричное произведение через NumPy backend | `./uray examples/numpy_backend.ur --backend=numpy` |

В корневом [README](../README.md) есть быстрый старт, обзор возможностей и пример кода U-Ray.
