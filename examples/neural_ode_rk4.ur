import nn

initial_state = nn.tensor([0.1, 0.4])
field_kernel = nn.tensor([
    [0.2, -0.1],
    [0.05, 0.3]
], true)
field_bias = nn.tensor([0.1, -0.2], true)
target = nn.tensor([0.4, 0.2])
parameters = [field_kernel, field_bias]

for epoch in range(40) {
    nn.zero_grad(parameters)
    final_state = nn.neural_ode_rk4(
        initial_state,
        field_kernel,
        field_bias,
        0.05,
        4
    )
    loss = nn.mse(final_state, target)
    nn.backward(loss)
    nn.sgd_update(parameters, 0.001)
}

final_state = nn.neural_ode_rk4(
    initial_state,
    field_kernel,
    field_bias,
    0.05,
    4
)
print("Neural ODE final-state shape:", nn.shape(final_state))
print("Neural ODE field-kernel shape:", nn.shape(field_kernel))
