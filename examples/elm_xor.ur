import nn
import linalg

inputs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
targets = [[0.0], [1.0], [1.0], [0.0]]

// Fixed tanh hidden units keep the example deterministic; the output layer
// is fit in closed form by ridge regression.
hidden_weights = [[10.0, 10.0], [10.0, 10.0]]
hidden_biases = [-5.0, -15.0]
features = nn.elm_features(inputs, hidden_weights, hidden_biases)
output_weights = nn.elm_solve(features, targets, 0.001)
predictions = linalg.matmul(features, output_weights)

print("ELM XOR predictions:", predictions)
for index in range(len(predictions)) {
    predicted_class = 0
    if predictions[index][0] >= 0.5 {
        predicted_class = 1
    }
    print("ELM XOR class:", predicted_class)
}
