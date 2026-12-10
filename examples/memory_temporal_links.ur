import nn

link = nn.tensor([
    [0.0, 0.0],
    [0.0, 0.0]
], true)
precedence = nn.tensor([0.0, 0.0])
write_events = [
    [1.0, 0.0],
    [0.0, 1.0],
    [0.0, 0.0]
]

for timestep in range(len(write_events)) {
    state = nn.memory_link_update(
        link,
        precedence,
        write_events[timestep]
    )
    link = state[0]
    precedence = state[1]
}

read_weights = nn.tensor([1.0, 0.0])
forward_weights = nn.memory_link_read(link, read_weights)
reverse_weights = nn.memory_link_read(link, read_weights, true)
content_weights = nn.tensor([0.4, 0.6])
mode_weights = nn.tensor([0.2, 0.6, 0.2])
mixed_read_weights = nn.memory_read_weights(
    content_weights,
    forward_weights,
    reverse_weights,
    mode_weights
)
print("Temporal link shape:", nn.shape(link))
print("Temporal precedence shape:", nn.shape(precedence))
print("Forward traversal mass:", nn.item(nn.reduce_sum(forward_weights)))
print("Reverse traversal mass:", nn.item(nn.reduce_sum(reverse_weights)))
print("Mixed read weights shape:", nn.shape(mixed_read_weights))
