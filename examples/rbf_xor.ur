import nn

nn.rand_seed(19)

centers = nn.tensor([
    [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]
], true)
head = nn.sequential([
    nn.linear_layer(4, 1),
    nn.activation_layer("sigmoid")
])
parameters = [centers, nn.parameters(head)]

inputs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
labels = [[0.0], [1.0], [1.0], [0.0]]

for epoch in range(100) {
    for sample_index in range(len(inputs)) {
        nn.zero_grad(parameters)
        features = nn.rbf_features(inputs[sample_index], centers, 3.0)
        prediction = nn.forward_layers(head, features)
        loss = nn.mse(prediction, labels[sample_index])
        nn.backward(loss)
        nn.sgd_update(parameters, 0.05)
    }
}

correct = 0
for sample_index in range(len(inputs)) {
    features = nn.rbf_features(inputs[sample_index], centers, 3.0)
    prediction = nn.forward_layers(head, features)
    probability = nn.item(nn.reduce_sum(prediction))
    predicted_class = 0
    if probability >= 0.5 {
        predicted_class = 1
    }
    if predicted_class == labels[sample_index][0] {
        correct = correct + 1
    }
}
accuracy = correct / len(inputs)
print("RBF XOR accuracy:", accuracy)
