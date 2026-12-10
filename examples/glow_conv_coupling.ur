import nn

func conv_conditioner(source, hidden_layer, output_layer) {
    channel_first = nn.permute(source, [2, 0, 1])
    hidden = nn.conv2d(
        channel_first, hidden_layer["W"], hidden_layer["b"], 1, 1
    )
    hidden = nn.tanh(hidden)
    raw = nn.conv2d(
        hidden, output_layer["W"], output_layer["b"], 1, 0
    )
    channel_last = nn.permute(raw, [1, 2, 0])
    parameters = nn.glow_split(channel_last, 2)
    log_scale = nn.multiply(nn.tanh(parameters[1]), 0.5)
    return [parameters[0], log_scale]
}

func conv_coupling(values, hidden_layer, output_layer) {
    parts = nn.glow_split(values, 2)
    parameters = conv_conditioner(parts[0], hidden_layer, output_layer)
    transformed = nn.actnorm_forward(parts[1], parameters[0], parameters[1])
    merged = nn.glow_merge(parts[0], transformed[0])
    return [merged, transformed[1]]
}

func conv_coupling_inverse(values, hidden_layer, output_layer) {
    parts = nn.glow_split(values, 2)
    parameters = conv_conditioner(parts[0], hidden_layer, output_layer)
    transformed = nn.actnorm_inverse(parts[1], parameters[0], parameters[1])
    merged = nn.glow_merge(parts[0], transformed[0])
    return [merged, transformed[1]]
}

images = [
    [
        [[0.1], [0.2], [0.3], [0.4]],
        [[0.2], [0.4], [0.6], [0.8]],
        [[0.3], [0.6], [0.9], [1.2]],
        [[0.4], [0.8], [1.2], [1.6]]
    ],
    [
        [[0.2], [0.1], [0.4], [0.3]],
        [[0.4], [0.2], [0.8], [0.6]],
        [[0.6], [0.3], [1.2], [0.9]],
        [[0.8], [0.4], [1.6], [1.2]]
    ]
]

nn.rand_seed(42)
hidden_layer = nn.conv2d_layer(2, 8, 3, 1, 1)
output_layer = nn.conv2d_layer(8, 4, 1, 1, 0)
parameters = [hidden_layer, output_layer]

for epoch in range(8) {
    for sample_index in range(len(images)) {
        nn.zero_grad(parameters)
        packed = nn.glow_squeeze(images[sample_index])
        transformed = conv_coupling(packed, hidden_layer, output_layer)
        latent = nn.reshape(transformed[0], [16])
        log_probability = nn.normal_log_prob(latent)
        log_probability = nn.add(log_probability, transformed[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.0002)
    }
}

check_packed = nn.glow_squeeze(images[0])
check_encoded = conv_coupling(check_packed, hidden_layer, output_layer)
check_decoded = conv_coupling_inverse(
    check_encoded[0], hidden_layer, output_layer
)
roundtrip_mse = nn.mse(check_decoded[0], check_packed)
roundtrip_error = nn.item(roundtrip_mse)
if roundtrip_error > 0.00000000000000000001 {
    throw "convolutional coupling inverse roundtrip failed"
}

base = [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
decoded = conv_coupling_inverse(base, hidden_layer, output_layer)
generated = nn.glow_unsqueeze(decoded[0])
print("Conv conditioner hidden kernel shape:", nn.shape(hidden_layer["W"]))
print("Conv coupling roundtrip MSE:", nn.item(roundtrip_mse))
print("Convolutional Glow generated shape:", nn.shape(generated))
