import nn

model = nn.sequential([
    nn.upsample_trilinear3d_layer([2, 2, 2], false)
])

volume = [[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]]
result = nn.forward_layers(model, volume)
print("Trilinear upsample output:", result)
