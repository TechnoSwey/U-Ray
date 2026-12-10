import nn

samples = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
weights = [[0.01, -0.02], [0.02, 0.03], [-0.01, 0.01]]
visible_bias = [0.0, 0.0, 0.0]
hidden_bias = [0.0, 0.0]

for epoch in range(20) {
    for sample_index in range(len(samples)) {
        state = nn.rbm_cd1_meanfield(
            samples[sample_index], weights, visible_bias, hidden_bias, 0.05
        )
        weights = state[0]
        visible_bias = state[1]
        hidden_bias = state[2]
    }
}

print("RBM weights:", weights)
print("RBM reconstruction probabilities:", state[3])
