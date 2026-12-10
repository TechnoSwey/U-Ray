import nn

inputs = [0.35, 0.55, 0.25]
targets = [0.0, 1.0, 0.0]
weight = nn.tensor([0.8], true)
threshold = nn.tensor([1.0], true)
parameters = [weight, threshold]

for epoch in range(50) {
    nn.zero_grad(parameters)
    membrane = nn.tensor([0.0])
    loss = 0.0
    for timestep in range(len(inputs)) {
        current = nn.multiply(weight, [inputs[timestep]])
        state = nn.lif_step(membrane, current, 0.9, threshold, 0.5)
        membrane = state[0]
        loss = nn.add(
            loss,
            nn.mse(state[1], [targets[timestep]])
        )
    }
    nn.backward(loss)
    nn.sgd_update(parameters, 0.005)
}

membrane = nn.tensor([0.0])
spike_count = 0.0
for timestep in range(len(inputs)) {
    current = nn.multiply(weight, [inputs[timestep]])
    state = nn.lif_step(membrane, current, 0.9, threshold, 0.5)
    membrane = state[0]
    spike_count = nn.add(spike_count, nn.item(nn.reduce_sum(state[1])))
}
print("LIF weight shape:", nn.shape(weight))
print("LIF spike count:", nn.item(spike_count))
print("LIF trainable threshold shape:", nn.shape(threshold))
print("LIF final membrane shape:", nn.shape(membrane))
