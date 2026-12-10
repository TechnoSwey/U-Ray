import nn

weights = nn.tensor([
    [0.5, 0.5],
    [0.5, 0.5]
], true)
pre_trace = nn.tensor([0.0, 0.0])
post_trace = nn.tensor([0.0, 0.0])
pre_events = [
    [1.0, 0.0],
    [0.0, 0.0],
    [1.0, 0.0]
]
post_events = [
    [0.0, 0.0],
    [0.0, 1.0],
    [0.0, 0.0]
]
rewards = [0.0, 1.0, -0.5]

for timestep in range(len(pre_events)) {
    state = nn.stdp_step(
        weights,
        pre_trace,
        post_trace,
        pre_events[timestep],
        post_events[timestep],
        0.1,
        0.4,
        0.5,
        0.8,
        0.0,
        1.0,
        rewards[timestep]
    )
    weights = state[0]
    pre_trace = state[1]
    post_trace = state[2]
}

print("STDP weight shape:", nn.shape(weights))
print("STDP total weight:", nn.item(nn.reduce_sum(weights)))
print("STDP pre trace shape:", nn.shape(pre_trace))
print("STDP post trace shape:", nn.shape(post_trace))
