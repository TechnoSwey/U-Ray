import nn

values = nn.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
pooled = nn.avg_pool2d(values, 2, 2)
print(nn.shape(pooled))
print(nn.item(nn.reduce_sum(pooled)))
