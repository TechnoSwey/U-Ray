import nn

// Two independent channel groups. With groups equal to input_channels,
// the same API becomes depthwise convolution.
nn.rand_seed(23)
model = nn.sequential([
    nn.conv2d_layer(4, 4, 3, 1, 1, 2)
])

images = [[
    [[1, 0, -1], [0, 1, 0], [-1, 0, 1]],
    [[0, 1, 0], [1, -1, 1], [0, 1, 0]],
    [[1, 1, 0], [0, -1, 0], [0, 1, 1]],
    [[0, -1, 1], [1, 0, 1], [-1, 0, 0]]
]]

result = nn.forward_layers(model, images)
print("Grouped Conv2D:", result)
