import nn

nn.rand_seed(42)
mean = nn.tensor([[0.1, -0.2], [0.3, 0.4]], true)
log_variance = nn.tensor([[-0.5, 0.2], [0.1, -0.3]], true)

latent = nn.reparameterize(mean, log_variance)
kl_loss = nn.kl_divergence_standard_normal(mean, log_variance)
loss = nn.add(nn.reduce_sum(latent), kl_loss)
nn.backward(loss)

print("Latent sample:", latent)
print("VAE KL:", nn.item(kl_loss))
print("Mean gradient:", nn.grad(mean))
