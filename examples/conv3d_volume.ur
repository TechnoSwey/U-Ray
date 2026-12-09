import nn

// Minimal 3D convolution on a NCDHW batch, without NumPy.
nn.rand_seed(31)
model = nn.sequential([
    nn.conv3d_layer(1, 2, 2, 1, 0)
])

volumes = [[[
    [[0, 1, 0], [1, 0, -1], [0, 1, 0]],
    [[1, 0, 1], [0, -1, 0], [1, 0, 1]],
    [[0, -1, 0], [1, 0, 1], [0, 1, 0]]
]]]

result = nn.forward_layers(model, volumes)
print("Conv3D output:", result)
