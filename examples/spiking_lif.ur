import nn

nn.rand_seed(17)
inputs = [
    [0.35, 0.1],
    [0.55, 0.7],
    [0.25, 0.2]
]
targets = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0]
]
connections = nn.linear_layer(2, 2)
recurrent_connections = nn.linear_layer(2, 2)
threshold = nn.tensor([1.0, 1.0], true)
parameters = [connections, recurrent_connections, threshold]

for epoch in range(50) {
    nn.zero_grad(parameters)
    membrane = nn.tensor([0.0, 0.0])
    previous_spikes = nn.tensor([0.0, 0.0])
    loss = 0.0
    for timestep in range(len(inputs)) {
        input_current = nn.forward(connections, inputs[timestep])
        recurrent_current = nn.forward(
            recurrent_connections,
            previous_spikes
        )
        current = nn.add(input_current, recurrent_current)
        state = nn.lif_step(membrane, current, 0.9, threshold, 0.5)
        membrane = state[0]
        previous_spikes = state[1]
        loss = nn.add(
            loss,
            nn.mse(state[1], targets[timestep])
        )
    }
    nn.backward(loss)
    nn.sgd_update(parameters, 0.005)
}

membrane = nn.tensor([0.0, 0.0])
previous_spikes = nn.tensor([0.0, 0.0])
spike_count = 0.0
for timestep in range(len(inputs)) {
    input_current = nn.forward(connections, inputs[timestep])
    recurrent_current = nn.forward(
        recurrent_connections,
        previous_spikes
    )
    current = nn.add(input_current, recurrent_current)
    state = nn.lif_step(membrane, current, 0.9, threshold, 0.5)
    membrane = state[0]
    previous_spikes = state[1]
    spike_count = nn.add(spike_count, nn.item(nn.reduce_sum(state[1])))
}
print("LIF connection shape:", nn.shape(connections["W"]))
print("LIF recurrent connection shape:", nn.shape(recurrent_connections["W"]))
print("LIF spike count:", nn.item(spike_count))
print("LIF trainable threshold shape:", nn.shape(threshold))
print("LIF final membrane shape:", nn.shape(membrane))
