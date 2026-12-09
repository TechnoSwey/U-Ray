import nn

model = nn.sequential([
    nn.upsample_nearest3d_layer([2, 1, 2])
])

volume = [[[[1, 2]]]]
result = nn.forward_layers(model, volume)
print("Nearest 3D upsample output:", result)
