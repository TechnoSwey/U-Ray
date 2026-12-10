import nn

samples = [
    [1.5, -1.4], [1.8, -0.8], [2.0, -1.0],
    [2.2, -0.6], [2.5, -1.2], [1.7, -1.5]
]
initial = nn.actnorm_init(samples)
shift = nn.tensor(initial[0], true)
log_scale = nn.tensor(initial[1], true)
parameters = [shift, log_scale]

for epoch in range(30) {
    for sample_index in range(len(samples)) {
        nn.zero_grad(parameters)
        transformed = nn.actnorm_forward(
            samples[sample_index], shift, log_scale
        )
        log_probability = nn.normal_log_prob(transformed[0])
        log_probability = nn.add(log_probability, transformed[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.001)
    }
}

decoded = nn.actnorm_inverse([0.0, 0.0], shift, log_scale)
print("ActNorm parameter shape:", nn.shape(shift))
print("ActNorm generated sample shape:", nn.shape(decoded[0]))
