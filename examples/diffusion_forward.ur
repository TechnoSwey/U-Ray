import nn

schedule = nn.diffusion_schedule(20, 0.0001, 0.02)
clean = nn.tensor([[0.1, 0.9], [0.8, 0.2]], true)
noise = nn.tensor([[0.3, -0.4], [-0.2, 0.5]], true)
noisy = nn.diffusion_q_sample(schedule, clean, [4, 12], noise)
forward_objective = nn.reduce_sum(nn.multiply(noisy, noisy))
nn.backward(forward_objective)

print("Noisy batch shape:", noisy)
print("Forward process sum:", nn.item(nn.reduce_sum(noisy)))
print("Clean gradient:", nn.grad(clean))
print("Noise gradient:", nn.grad(noise))
