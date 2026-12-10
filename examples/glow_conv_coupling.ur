import nn

func conv_conditioner(source, weight, bias) {
    channel_first = nn.permute(source, [2, 0, 1])
    raw = nn.conv2d(channel_first, weight, bias, 1, 1)
    channel_last = nn.permute(raw, [1, 2, 0])
    parameters = nn.glow_split(channel_last, 2)
    log_scale = nn.multiply(nn.tanh(parameters[1]), 0.5)
    return [parameters[0], log_scale]
}

func conv_coupling(values, weight, bias) {
    parts = nn.glow_split(values, 2)
    parameters = conv_conditioner(parts[0], weight, bias)
    transformed = nn.actnorm_forward(parts[1], parameters[0], parameters[1])
    merged = nn.glow_merge(parts[0], transformed[0])
    return [merged, transformed[1]]
}

func conv_coupling_inverse(values, weight, bias) {
    parts = nn.glow_split(values, 2)
    parameters = conv_conditioner(parts[0], weight, bias)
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

conv_weight = nn.tensor([
    [
        [[0.01, 0.00, -0.01], [0.01, 0.00, -0.01], [0.01, 0.00, -0.01]],
        [[0.005, 0.005, 0.005], [0.00, 0.00, 0.00], [-0.005, -0.005, -0.005]]
    ],
    [
        [[0.00, 0.01, 0.00], [0.00, -0.02, 0.00], [0.00, 0.01, 0.00]],
        [[0.01, 0.00, -0.01], [0.01, 0.00, -0.01], [0.01, 0.00, -0.01]]
    ],
    [
        [[-0.01, 0.00, 0.01], [-0.01, 0.00, 0.01], [-0.01, 0.00, 0.01]],
        [[0.00, -0.01, 0.00], [0.00, 0.02, 0.00], [0.00, -0.01, 0.00]]
    ],
    [
        [[0.00, -0.01, 0.00], [0.00, 0.02, 0.00], [0.00, -0.01, 0.00]],
        [[-0.01, 0.00, 0.01], [-0.01, 0.00, 0.01], [-0.01, 0.00, 0.01]]
    ]
], true)
conv_bias = nn.tensor([0.0, 0.0, 0.0, 0.0], true)
parameters = [conv_weight, conv_bias]

for epoch in range(8) {
    for sample_index in range(len(images)) {
        nn.zero_grad(parameters)
        packed = nn.glow_squeeze(images[sample_index])
        transformed = conv_coupling(packed, conv_weight, conv_bias)
        latent = nn.reshape(transformed[0], [16])
        log_probability = nn.normal_log_prob(latent)
        log_probability = nn.add(log_probability, transformed[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.0002)
    }
}

check_packed = nn.glow_squeeze(images[0])
check_encoded = conv_coupling(check_packed, conv_weight, conv_bias)
check_decoded = conv_coupling_inverse(
    check_encoded[0], conv_weight, conv_bias
)
roundtrip_mse = nn.mse(check_decoded[0], check_packed)
roundtrip_error = nn.item(roundtrip_mse)
if roundtrip_error > 0.00000000000000000001 {
    throw "convolutional coupling inverse roundtrip failed"
}

base = [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
decoded = conv_coupling_inverse(base, conv_weight, conv_bias)
generated = nn.glow_unsqueeze(decoded[0])
print("Conv conditioner kernel shape:", nn.shape(conv_weight))
print("Conv coupling roundtrip MSE:", nn.item(roundtrip_mse))
print("Convolutional Glow generated shape:", nn.shape(generated))
