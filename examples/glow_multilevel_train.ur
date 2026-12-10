import nn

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
    ],
    [
        [[0.3], [0.2], [0.1], [0.4]],
        [[0.6], [0.4], [0.2], [0.8]],
        [[0.9], [0.6], [0.3], [1.2]],
        [[1.2], [0.8], [0.4], [1.6]]
    ]
]

shift1 = nn.tensor([0.0, 0.0, 0.0, 0.0], true)
log_scale1 = nn.tensor([0.0, 0.0, 0.0, 0.0], true)
mix1 = nn.tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
], true)
weights1 = nn.tensor([
    [0.01, -0.01, 0.02, 0.01, -0.02, 0.01, 0.01, -0.01],
    [-0.01, 0.02, 0.01, -0.02, 0.01, 0.02, -0.01, 0.01],
    [0.02, 0.01, -0.01, 0.02, 0.01, -0.01, 0.02, 0.01],
    [0.01, -0.02, 0.01, 0.01, -0.01, 0.02, 0.01, -0.02]
], true)
bias1 = nn.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], true)

shift2 = nn.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], true)
log_scale2 = nn.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], true)
mix2 = nn.tensor([
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
], true)
weights2 = nn.tensor([
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
], true)
bias2 = nn.tensor([
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
], true)

parameters = [
    shift1, log_scale1, mix1, weights1, bias1,
    shift2, log_scale2, mix2, weights2, bias2
]

for epoch in range(12) {
    for sample_index in range(len(images)) {
        nn.zero_grad(parameters)
        packed1 = nn.glow_squeeze(images[sample_index])
        normalized1 = nn.actnorm_forward(packed1, shift1, log_scale1)
        mixed1 = nn.glow_mix(normalized1[0], mix1)
        coupled1 = nn.realnvp_coupling(
            mixed1[0], weights1, bias1, [1, 1, 0, 0], 0.5
        )
        split1 = nn.glow_split(coupled1[0], 2)

        packed2 = nn.glow_squeeze(split1[0])
        normalized2 = nn.actnorm_forward(packed2, shift2, log_scale2)
        mixed2 = nn.glow_mix(normalized2[0], mix2)
        coupled2 = nn.realnvp_coupling(
            mixed2[0], weights2, bias2,
            [1, 1, 1, 1, 0, 0, 0, 0], 0.5
        )
        split2 = nn.glow_split(coupled2[0], 4)

        latent1 = nn.reshape(split1[1], [8])
        latent2_retained = nn.reshape(split2[0], [4])
        latent2_factored = nn.reshape(split2[1], [4])
        log_probability = nn.normal_log_prob(latent1)
        log_probability = nn.add(
            log_probability, nn.normal_log_prob(latent2_retained)
        )
        log_probability = nn.add(
            log_probability, nn.normal_log_prob(latent2_factored)
        )
        log_probability = nn.add(log_probability, normalized1[1])
        log_probability = nn.add(log_probability, mixed1[1])
        log_probability = nn.add(log_probability, coupled1[1])
        log_probability = nn.add(log_probability, normalized2[1])
        log_probability = nn.add(log_probability, mixed2[1])
        log_probability = nn.add(log_probability, coupled2[1])
        loss = nn.multiply(log_probability, -1.0)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.0001)
    }
}

base2_retained = [[[0.0, 0.0, 0.0, 0.0]]]
base2_factored = [[[0.0, 0.0, 0.0, 0.0]]]
base2 = nn.glow_merge(base2_retained, base2_factored)
uncoupled2 = nn.realnvp_coupling_inverse(
    base2, weights2, bias2, [1, 1, 1, 1, 0, 0, 0, 0], 0.5
)
unmixed2 = nn.glow_mix_inverse(uncoupled2[0], mix2)
decoded2 = nn.actnorm_inverse(unmixed2[0], shift2, log_scale2)
retained1 = nn.glow_unsqueeze(decoded2[0])

factored1 = [
    [[0.0, 0.0], [0.0, 0.0]],
    [[0.0, 0.0], [0.0, 0.0]]
]
merged1 = nn.glow_merge(retained1, factored1)
uncoupled1 = nn.realnvp_coupling_inverse(
    merged1, weights1, bias1, [1, 1, 0, 0], 0.5
)
unmixed1 = nn.glow_mix_inverse(uncoupled1[0], mix1)
decoded1 = nn.actnorm_inverse(unmixed1[0], shift1, log_scale1)
generated = nn.glow_unsqueeze(decoded1[0])

print("Two-level Glow latent shapes:", nn.shape(split1[1]), nn.shape(split2[1]))
print("Two-level Glow generated shape:", nn.shape(generated))
