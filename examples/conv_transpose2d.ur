import nn

// Upsample a small NCHW feature map with the built-in C backend.
model = nn.sequential([
    nn.conv_transpose2d_layer(1, 2, 3, 2, 1, 1)
])

feature_map = [[[[1, 0], [0, 1]]]]
result = nn.forward_layers(model, feature_map)
print("ConvTranspose2D output:", result)
