import nn

nn.rand_seed(23)

schedule = nn.diffusion_schedule(8, 0.01, 0.08)
model = nn.sequential([
    nn.linear_layer(2, 8),
    nn.activation_layer("tanh"),
    nn.linear_layer(8, 1)
])
parameters = nn.parameters(model)

clean_values = [-0.9, -0.3, 0.4, 0.85]
noise_values = [0.7, -0.6, 0.2, -0.4]
initial_loss = 0.0
last_loss = 0.0

for epoch in range(60) {
    epoch_loss = 0.0
    for sample_index in range(len(clean_values)) {
        timestep = (epoch + sample_index) % 8
        clean = [clean_values[sample_index]]
        noise = [noise_values[sample_index]]
        noisy = nn.diffusion_q_sample(schedule, clean, timestep, noise)
        model_input = [
            nn.item(nn.reduce_sum(noisy)),
            timestep / 7.0
        ]

        nn.zero_grad(parameters)
        predicted_noise = nn.forward_layers(model, model_input)
        loss = nn.mse(predicted_noise, noise)
        nn.backward(loss)
        nn.sgd_update(parameters, 0.04)
        epoch_loss = epoch_loss + nn.item(loss)
    }
    last_loss = epoch_loss / len(clean_values)
    if epoch == 0 {
        initial_loss = last_loss
    }
}

starting_noise = nn.reparameterize([0.0], [0.0])
generated_value = nn.item(nn.reduce_sum(starting_noise))
for reverse_timestep in range(7, -1, -1) {
    predicted_noise = nn.forward_layers(
        model, [generated_value, reverse_timestep / 7.0]
    )
    previous = nn.diffusion_p_sample(
        schedule, [generated_value], reverse_timestep, predicted_noise
    )
    generated_value = nn.item(nn.reduce_sum(previous))
}

print("Diffusion train initial loss:", initial_loss)
print("Diffusion train final loss:", last_loss)
print("Diffusion noise loss decreased:", last_loss < initial_loss)
print("Generated sample:", generated_value)
