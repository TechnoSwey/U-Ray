import nn

samples = [
    [1.5, -1.4], [1.8, -0.8], [2.0, -1.0],
    [2.2, -0.6], [2.5, -1.2], [1.7, -1.5]
]
mixing = nn.tensor([[1.0, 0.0], [0.0, 1.0]], true)

for epoch in range(40) {
    for sample_index in range(len(samples)) {
        nn.zero_grad(mixing)
        transformed = nn.glow_mix(samples[sample_index], mixing)
        log_probability = nn.normal_log_prob(transformed[0])
        log_probability = nn.add(log_probability, transformed[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(mixing, 0.001)
    }
}

decoded = nn.glow_mix_inverse([0.0, 0.0], mixing)
print("Glow mixing matrix shape:", nn.shape(mixing))
print("Glow generated sample shape:", nn.shape(decoded[0]))
