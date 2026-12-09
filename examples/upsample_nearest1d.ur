import nn

model = nn.sequential([
    nn.upsample_nearest1d_layer(3)
])

sequence = [[1, 2]]
result = nn.forward_layers(model, sequence)
print("Nearest 1D upsample output:", result)
