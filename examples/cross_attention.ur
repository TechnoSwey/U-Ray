// A differentiable cross-attention decoder step with padding masks.
import nn

nn.rand_seed(29)

query = [
    [0.1, 0.2, -0.1, 0.4],
    [0.5, -0.2, 0.3, 0.7]
]
context = [
    [0.2, -0.1, 0.3],
    [0.5, 0.6, -0.2],
    [0.0, 0.0, 0.0]
]
key_padding_mask = [false, false, true]
query_padding_mask = [false, true]
targets = [
    [0.2, 0.1],
    [0.0, 0.0]
]

model = nn.sequential([
    nn.cross_attention_layer(4, 3, 2),
    nn.linear_layer(4, 2)
])
prediction = nn.forward_layers(
    model,
    query,
    true,
    context,
    key_padding_mask,
    query_padding_mask
)
loss = nn.mse(prediction, targets)
nn.backward(loss)
nn.sgd_update(nn.parameters(model), 0.01)
nn.zero_grad(model)

print("Cross-attention loss:", nn.item(loss))
print("Masked output shape:", nn.shape(nn.tensor(prediction)))
