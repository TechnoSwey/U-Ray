import nn

schedule = nn.diffusion_schedule(20, 0.0001, 0.02)
cosine_schedule = nn.diffusion_cosine_schedule(20)
print("Cosine alpha bar final:", cosine_schedule["alpha_bars"][19])
clean = nn.tensor([[0.1, 0.9], [0.8, 0.2]], true)
noise = nn.tensor([[0.3, -0.4], [-0.2, 0.5]], true)
noisy = nn.diffusion_q_sample(schedule, clean, [4, 12], noise)
forward_objective = nn.reduce_sum(nn.multiply(noisy, noisy))
nn.backward(forward_objective)

print("Noisy batch shape:", noisy)
print("Forward process sum:", nn.item(nn.reduce_sum(noisy)))
print("Clean gradient:", nn.grad(clean))
print("Noise gradient:", nn.grad(noise))

reverse_input = nn.tensor([[0.4, -0.1], [0.7, 0.5]], true)
predicted_noise = nn.tensor([[0.05, -0.08], [0.1, -0.03]], true)
reverse_noise = nn.tensor([[0.2, -0.1], [0.05, 0.3]])
denoised = nn.diffusion_p_sample(
    schedule, reverse_input, [4, 12], predicted_noise, reverse_noise
)
reverse_objective = nn.reduce_sum(nn.multiply(denoised, denoised))
nn.backward(reverse_objective)
print("Reverse step sum:", nn.item(nn.reduce_sum(denoised)))
print("Predicted-noise gradient:", nn.grad(predicted_noise))
