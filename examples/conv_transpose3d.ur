import nn

// Upsample a small volume with the built-in C backend.
model = nn.sequential([
    nn.conv_transpose3d_layer(1, 2, [2, 1, 1], 2, 0, 1)
])

volume = [[[[[1]], [[-0.5]]]]]
result = nn.forward_layers(model, volume)
print("ConvTranspose3D output:", result)
