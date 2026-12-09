import nn

// A dependency-free U-Net-style spatial upsampling block.
model = nn.sequential([
    nn.upsample_nearest2d_layer([2, 3])
])

feature_map = [[[1, 2], [3, 4]]]
result = nn.forward_layers(model, feature_map)
print("Nearest upsample output:", result)
