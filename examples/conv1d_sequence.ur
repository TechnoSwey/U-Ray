// Train a small channels-first Conv1D model on a synthetic sequence target.
import nn

nn.rand_seed(43)

inputs = nn.tensor([[[0.2, -0.4, 0.7, 0.1]]])
targets = nn.tensor([[[0.0, 0.0, 0.0, 0.0]]])
model = nn.sequential([
    nn.conv1d_layer(1, 1, 3, 1, 1)
])

for epoch in range(20) {
    nn.zero_grad([model])
    prediction = nn.forward_layers(model, inputs, true)
    difference = nn.sub(prediction, targets)
    loss = nn.mean(nn.multiply(difference, difference))
    nn.backward(loss)
    nn.sgd_update(nn.parameters(model), 0.05)
}

prediction = nn.forward_layers(model, inputs, false)
print("Output shape:", nn.shape(prediction))
print("Final loss:", nn.item(loss))
