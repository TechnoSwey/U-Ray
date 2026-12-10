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
input_kernel = nn.tensor([[0.2, 0.1]], true)
transition = nn.tensor([
    [0.5, 0.1],
    [0.2, 0.4]
], true)
output_kernel = nn.tensor([[0.3], [0.2]], true)
initial_state = nn.tensor([0.0, 0.0])
parameters = [input_kernel, transition, output_kernel]

for epoch in range(20) {
    nn.zero_grad(parameters)
    states = nn.ssm_linear_scan(
        inputs,
        input_kernel,
        transition,
        output_kernel,
        initial_state
    )
    loss = nn.mse(states[0], targets)
    nn.backward(loss)
    nn.sgd_update(parameters, 0.0005)
}

states = nn.ssm_linear_scan(
    inputs,
    input_kernel,
    transition,
    output_kernel,
    initial_state
)
print("Linear SSM output shape:", nn.shape(states[0]))
print("Linear SSM final-state shape:", nn.shape(states[1]))
print("Linear SSM transition shape:", nn.shape(transition))
