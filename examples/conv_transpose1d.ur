import nn

// Upsample a one-dimensional sequence with the built-in C backend.
model = nn.sequential([
    nn.conv_transpose1d_layer(1, 2, 3, 2, 1, 1)
])

sequence = [[[0, 1, -1]]]
result = nn.forward_layers(model, sequence)
print("ConvTranspose1D output:", result)
