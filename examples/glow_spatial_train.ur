import nn

images = [
    [[[1.0], [0.5]], [[0.3], [1.2]]],
    [[[2.0], [1.0]], [[0.6], [2.4]]],
    [[[1.5], [0.75]], [[0.45], [1.8]]]
]
flat_batch = [
    [1.0, 0.5, 0.3, 1.2],
    [2.0, 1.0, 0.6, 2.4],
    [1.5, 0.75, 0.45, 1.8]
]
initial = nn.actnorm_init(flat_batch)
shift = nn.tensor(initial[0], true)
log_scale = nn.tensor(initial[1], true)
mixing = nn.tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
], true)
coupling_weights = nn.tensor([
    [0.01, -0.01, 0.02, 0.01, -0.02, 0.01, 0.01, -0.01],
    [-0.01, 0.02, 0.01, -0.02, 0.01, 0.02, -0.01, 0.01],
    [0.02, 0.01, -0.01, 0.02, 0.01, -0.01, 0.02, 0.01],
    [0.01, -0.02, 0.01, 0.01, -0.01, 0.02, 0.01, -0.02]
], true)
coupling_bias = nn.tensor(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], true
)
parameters = [shift, log_scale, mixing, coupling_weights, coupling_bias]

for epoch in range(20) {
    for sample_index in range(len(images)) {
        nn.zero_grad(parameters)
        packed = nn.glow_squeeze(images[sample_index])
        flat = nn.reshape(packed, [4])
        normalized = nn.actnorm_forward(flat, shift, log_scale)
        spatial = nn.reshape(normalized[0], [1, 1, 4])
        mixed = nn.glow_mix(spatial, mixing)
        coupled = nn.realnvp_coupling(
            mixed[0], coupling_weights, coupling_bias, [1, 1, 0, 0], 0.5
        )
        factorized = nn.glow_split(coupled[0], 2)
        retained_latent = nn.reshape(factorized[0], [2])
        factored_latent = nn.reshape(factorized[1], [2])
        log_probability = nn.normal_log_prob(retained_latent)
        log_probability = nn.add(
            log_probability, nn.normal_log_prob(factored_latent)
        )
        log_probability = nn.add(log_probability, normalized[1])
        log_probability = nn.add(log_probability, mixed[1])
        log_probability = nn.add(log_probability, coupled[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.0005)
    }
}

base_retained = [[[0.0, 0.0]]]
base_factored = [[[0.0, 0.0]]]
base = nn.glow_merge(base_retained, base_factored)
uncoupled = nn.realnvp_coupling_inverse(
    base, coupling_weights, coupling_bias, [1, 1, 0, 0], 0.5
)
unmixed = nn.glow_mix_inverse(uncoupled[0], mixing)
decoded_flat = nn.actnorm_inverse(
    nn.reshape(unmixed[0], [4]), shift, log_scale
)
generated = nn.glow_unsqueeze(
    nn.reshape(decoded_flat[0], [1, 1, 4])
)
print("Spatial Glow packed shape:", nn.shape(packed))
print("Spatial Glow generated shape:", nn.shape(generated))
