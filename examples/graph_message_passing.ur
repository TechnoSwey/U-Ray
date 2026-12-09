// Minimal differentiable graph message passing using U-Ray-native operations.
// Nodes 0, 1, and 2 each receive their own feature and one neighbor feature.
import nn

nn.rand_seed(71)

features = nn.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0]
])
targets = nn.tensor([
    [0.4, 0.2],
    [0.2, 0.4],
    [0.4, 0.4]
])
edge_sources = [0, 1, 2, 0, 1, 2]
edge_targets = [0, 1, 2, 1, 2, 0]
model = nn.sequential([
    nn.graph_conv_layer(2, 2, edge_sources, edge_targets)
])

for epoch in range(20) {
    nn.zero_grad([model])
    prediction = nn.forward_layers(model, features, true)
    difference = nn.sub(prediction, targets)
    loss = nn.mean(nn.multiply(difference, difference))
    nn.backward(loss)
    nn.sgd_update(nn.parameters(model), 0.05)
}

print("Final training loss:", nn.item(loss))
print("Trained node predictions:", nn.forward_layers(model, features, false))
