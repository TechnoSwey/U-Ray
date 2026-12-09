import nn

values = nn.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
weights = nn.tensor([[[1.0, 1.0]]])
bias = nn.tensor([0.0])
result = nn.conv1d(values, weights, bias, 1, 0, 2)
print(nn.shape(result))
print(nn.item(nn.reduce_sum(result)))
