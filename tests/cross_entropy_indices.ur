import nn

logits = nn.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]], true)
loss = nn.cross_entropy_indices(logits, [0, 2])
nn.backward(loss)

print(nn.item(loss))
print(nn.shape(nn.grad(logits)))
