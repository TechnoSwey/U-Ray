import nn

nodes = [[0.0, 0.0], [1.0, 1.0]]
edges = [[0, 1, 0]]
errors = [0.0, 0.0]
samples = [
    [0.1, 0.2], [0.2, 0.1], [0.85, 0.9],
    [0.9, 0.8], [0.15, 0.25], [0.8, 0.95]
]

for epoch in range(12) {
    for sample_index in range(len(samples)) {
        state = nn.gng_step(
            nodes, edges, errors, samples[sample_index], 0.2, 0.04, 8
        )
        nodes = state[0]
        edges = state[1]
        errors = state[2]
    }
}

state = nn.gng_insert(nodes, edges, errors, 0.5)
nodes = state[0]
edges = state[1]
errors = state[2]
print("GNG nodes:", nodes)
print("GNG edges:", edges)
print("GNG errors:", errors)
