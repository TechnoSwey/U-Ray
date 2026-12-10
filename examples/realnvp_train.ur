import nn

samples = [
    [1.5, -1.4], [1.8, -0.8], [2.0, -1.0],
    [2.2, -0.6], [2.5, -1.2], [1.7, -1.5]
]

weights_a = nn.tensor([
    [0.02, 0.03, -0.02, 0.01],
    [0.01, -0.02, 0.03, 0.02]
], true)
bias_a = nn.tensor([0.0, 0.0, 0.0, 0.0], true)
weights_b = nn.tensor([
    [-0.01, 0.02, 0.01, -0.03],
    [0.03, 0.01, -0.02, 0.02]
], true)
bias_b = nn.tensor([0.0, 0.0, 0.0, 0.0], true)
parameters = [weights_a, bias_a, weights_b, bias_b]

for epoch in range(60) {
    for sample_index in range(len(samples)) {
        nn.zero_grad(parameters)
        first = nn.realnvp_coupling(
            samples[sample_index], weights_a, bias_a, [1, 0], 0.5
        )
        second = nn.realnvp_coupling(
            first[0], weights_b, bias_b, [0, 1], 0.5
        )
        log_probability = nn.normal_log_prob(second[0])
        log_probability = nn.add(log_probability, first[1])
        log_probability = nn.add(log_probability, second[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.01)
    }
}

base = [0.0, 0.0]
decoded_b = nn.realnvp_coupling_inverse(
    base, weights_b, bias_b, [0, 1], 0.5
)
decoded_a = nn.realnvp_coupling_inverse(
    decoded_b[0], weights_a, bias_a, [1, 0], 0.5
)
print("RealNVP conditioner shape:", nn.shape(weights_a))
print("RealNVP generated sample shape:", nn.shape(decoded_a[0]))
