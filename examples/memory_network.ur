import nn

memory = nn.tensor([
    [0.8, -0.2],
    [-0.1, 0.9],
    [0.4, 0.3]
], true)
query = nn.tensor([0.6, -0.35], true)
write_value = nn.tensor([-0.5, 0.75], true)
erase = nn.tensor([0.2, 0.35], true)
add = nn.tensor([0.1, -0.3], true)
parameters = [memory, query, write_value, erase, add]
target_read = [0.2, 0.8]
target_memory = [
    [0.6, 0.0],
    [-0.2, 0.7],
    [0.1, 0.4]
]

for epoch in range(40) {
    nn.zero_grad(parameters)
    read_result = nn.memory_read(memory, query, 0.75)
    written_memory = nn.memory_write(
        memory, query, write_value, 0.3, 0.75
    )
    erased_memory = nn.memory_update(
        memory, read_result[1], erase, add
    )
    read_loss = nn.mse(read_result[0], target_read)
    write_loss = nn.add(
        nn.mse(written_memory, target_memory),
        nn.mse(erased_memory, target_memory)
    )
    loss = nn.add(read_loss, nn.multiply(write_loss, 0.1))
    nn.backward(loss)
    nn.sgd_update(parameters, 0.02)
}

result = nn.memory_read(memory, query, 0.75)
print("Memory attention weights:", result[1])
print("Memory read vector:", result[0])
print("Memory erase vector shape:", nn.shape(erase))
print("Memory matrix shape:", nn.shape(memory))
