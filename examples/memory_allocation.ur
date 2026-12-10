import nn

usage = nn.tensor([0.1, 0.5, 0.9], true)
read_weights = nn.tensor([0.0, 1.0, 0.0])
write_weights = nn.tensor([0.0, 0.0, 0.1])

usage = nn.memory_usage_update(
    usage,
    read_weights,
    write_weights,
    0.5
)
allocation = nn.memory_allocation(usage)
content_weights = nn.tensor([0.7, 0.2, 0.1])
write_gate = 0.7
write_weights = nn.memory_write_weights(
    content_weights,
    allocation,
    write_gate
)
print("Memory usage shape:", nn.shape(usage))
print("Memory allocation shape:", nn.shape(allocation))
print("Memory allocation mass:", nn.item(nn.reduce_sum(allocation)))
print("Memory write-weight shape:", nn.shape(write_weights))
print("Memory write-weight mass:", nn.item(nn.reduce_sum(write_weights)))
