import nn

samples = [
    [1.5, -1.4], [1.8, -0.8], [2.0, -1.0],
    [2.2, -0.6], [2.5, -1.2], [1.7, -1.5]
]

shift_a = nn.tensor([0.0, 0.0], true)
scale_a = nn.tensor([0.0, 0.0], true)
shift_b = nn.tensor([0.0, 0.0], true)
scale_b = nn.tensor([0.0, 0.0], true)
parameters = [shift_a, scale_a, shift_b, scale_b]

for epoch in range(80) {
    for sample_index in range(len(samples)) {
        nn.zero_grad(parameters)
        first = nn.affine_coupling(
            samples[sample_index], shift_a, scale_a, [1, 0]
        )
        second = nn.affine_coupling(
            first[0], shift_b, scale_b, [0, 1]
        )
        log_probability = nn.normal_log_prob(second[0])
        log_probability = nn.add(log_probability, first[1])
        log_probability = nn.add(log_probability, second[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.01)
    }
}

base_sample = [0.0, 0.0]
decoded_b = nn.affine_coupling_inverse(
    base_sample, shift_b, scale_b, [0, 1]
)
decoded_a = nn.affine_coupling_inverse(
    decoded_b[0], shift_a, scale_a, [1, 0]
)
print("Flow learned shift shape:", nn.shape(shift_a))
print("Flow learned scale shape:", nn.shape(scale_a))
print("Flow generated base sample shape:", nn.shape(decoded_a[0]))
