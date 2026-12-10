import nn

samples = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
weights = [[0.01, -0.02], [0.02, 0.03], [-0.01, 0.01]]
visible_bias = [0.0, 0.0, 0.0]
hidden_bias = [0.0, 0.0]
learning_rate = 0.05
gibbs_steps = 1

for epoch in range(30) {
    for sample_index in range(len(samples)) {
        seed = epoch * len(samples) + sample_index
        state = nn.rbm_cd(
            samples[sample_index], weights, visible_bias, hidden_bias,
            learning_rate, gibbs_steps, seed
        )
        weights = state[0]
        visible_bias = state[1]
        hidden_bias = state[2]
    }
}

print("RBM learned weights:", weights)
print("RBM reconstruction probabilities:", state[3])
print("RBM sampled reconstruction:", state[4])
