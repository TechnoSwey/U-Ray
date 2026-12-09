import nn

nn.rand_seed(43)
inputs = nn.tensor([[[1.0, 2.0, 3.0, 4.0]]])
model = nn.sequential([nn.conv1d_layer(1, 2, 3, 1, 1)])
prediction = nn.forward_layers(model, inputs, false)
print(nn.shape(prediction))
