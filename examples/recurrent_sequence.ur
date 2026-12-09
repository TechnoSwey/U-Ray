// Batch-first sequence regression with a GRU and differentiable BPTT.
import nn

nn.rand_seed(37)
X = [
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
    [[1.0, 1.0], [0.5, 0.0], [0.0, 0.0]],
    [[0.2, 0.8], [0.0, 0.0], [0.0, 0.0]],
    [[0.9, 0.1], [0.1, 0.9], [0.7, 0.3]]
]
Y = [
    [[0.0], [1.0], [1.0]],
    [[1.0], [0.5], [0.0]],
    [[0.8], [0.0], [0.0]],
    [[1.0], [1.0], [1.0]]
]
lengths = [3, 2, 1, 3]

model = nn.sequential([
    nn.gru_layer(2, 4, 2, true, 0.1),
    nn.linear_layer(8, 1)
])
history = nn.train_sequence_layers(
    model, X, Y, lengths, 8, 0.02, 2, "mse", "adam", false
)
metrics = nn.evaluate_sequence_layers(model, X, Y, lengths, "mse")
predictions = nn.predict_sequence_layers(model, X, lengths, 4)
print("Training epochs:", len(history))
print("Masked sequence loss:", metrics[0])
print("Prediction shape:", nn.shape(nn.tensor(predictions)))
