import nn

model = nn.sequential([
    nn.upsample_bilinear2d_layer(2, false)
])

feature_map = [[[1, 2], [3, 4]]]
result = nn.forward_layers(model, feature_map)
print("Bilinear upsample output:", result)
