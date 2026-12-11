import nn

inputs = [
    [1.0],
    [0.0],
    [1.0],
    [0.0]
]
targets = [
    [0.2],
    [0.3],
    [0.35],
    [0.4]
]
input_kernel = nn.tensor([[0.4]], true)
decay = nn.tensor([0.6], true)
output_kernel = nn.tensor([[0.5]], true)
initial_state = nn.tensor([0.0])
parameters = [input_kernel, decay, output_kernel]

for epoch in range(30) {
    nn.zero_grad(parameters)
    states = nn.ssm_associative_scan(
        inputs,
        input_kernel,
        decay,
        output_kernel,
        initial_state
    )
    loss = nn.mse(states[0], targets)
    nn.backward(loss)
    nn.sgd_update(parameters, 0.001)
}

states = nn.ssm_associative_scan(
    inputs,
    input_kernel,
    decay,
    output_kernel,
    initial_state
)
print("Associative SSM output shape:", nn.shape(states[0]))
print("Associative SSM final-state shape:", nn.shape(states[1]))
