import nn

samples = [
    [1.5, -1.4], [1.8, -0.8], [2.0, -1.0],
    [2.2, -0.6], [2.5, -1.2], [1.7, -1.5]
]

conditioner_weights = nn.tensor([
    [0.01, 0.02, -0.01, 0.03],
    [0.0, 0.0, 0.0, 0.0]
], true)
conditioner_bias = nn.tensor(
    [0.0, 0.0, 0.0, 0.0], true
)
parameters = [conditioner_weights, conditioner_bias]

for epoch in range(80) {
    for sample_index in range(len(samples)) {
        nn.zero_grad(parameters)
        transformed = nn.maf_forward(
            samples[sample_index],
            conditioner_weights,
            conditioner_bias,
            0.5
        )
        log_probability = nn.normal_log_prob(transformed[0])
        log_probability = nn.add(log_probability, transformed[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.01)
    }
}

decoded = nn.maf_inverse(
    [0.0, 0.0], conditioner_weights, conditioner_bias, 0.5
)
print("MAF conditioner shape:", nn.shape(conditioner_weights))
print("MAF generated sample shape:", nn.shape(decoded[0]))
