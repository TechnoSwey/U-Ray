// Token IDs -> trainable embeddings -> causal Transformer -> per-token output.
import nn

nn.rand_seed(23)

model = nn.sequential([
    nn.embedding_layer(8, 4),
    nn.positional_encoding_layer(3, 4),
    nn.transformer_block(4, 2, 8, 0.0, true),
    nn.linear_layer(4, 4)
])

tokens = [
    [1, 2, 3],
    [2, 3, 4]
]
targets = [
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0]
    ],
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]
]

history = nn.train_layers(model, tokens, targets, 2, 0.001, 2, "mse", "adam", false)
predictions = nn.predict_layers(model, tokens, 2)
print("Training epochs:", len(history))
print("Prediction shape:", nn.shape(nn.tensor(predictions)))
