import nn

codebook = [
    [[0.0, 0.0], [0.0, 1.0]],
    [[1.0, 0.0], [1.0, 1.0]]
]
samples = [
    [0.1, 0.2], [0.2, 0.8], [0.8, 0.1], [0.9, 0.85]
]

for epoch in range(20) {
    learning_rate = 0.4 * (1.0 - epoch / 20.0)
    radius = 1.2 * (1.0 - epoch / 20.0) + 0.2
    for sample_index in range(len(samples)) {
        codebook = nn.som_update(
            codebook, samples[sample_index], learning_rate, radius
        )
    }
}

winner = nn.som_bmu([0.9, 0.85], codebook)
print("SOM BMU:", winner)
print("SOM codebook:", codebook)
