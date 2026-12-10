import nn

nn.rand_seed(42)

encoder = nn.sequential([
    nn.linear_layer(2, 4),
    nn.activation_layer("tanh")
])
mean_head = nn.sequential([
    nn.linear_layer(4, 2)
])
log_variance_head = nn.sequential([
    nn.linear_layer(4, 2)
])
decoder = nn.sequential([
    nn.linear_layer(2, 4),
    nn.activation_layer("tanh"),
    nn.linear_layer(4, 2),
    nn.activation_layer("sigmoid")
])
parameters = [encoder, mean_head, log_variance_head, decoder]
samples = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
initial_loss = 0.0
last_loss = 0.0

for epoch in range(20) {
    epoch_loss = 0.0
    for sample_index in range(len(samples)) {
        nn.zero_grad(parameters)
        source = samples[sample_index]
        encoded = nn.forward_layers(encoder, source)
        mean = nn.forward_layers(mean_head, encoded)
        log_variance = nn.forward_layers(log_variance_head, encoded)
        latent = nn.reparameterize(mean, log_variance)
        reconstruction = nn.forward_layers(decoder, latent)

        difference = nn.sub(reconstruction, source)
        reconstruction_loss = nn.reduce_sum(
            nn.multiply(difference, difference)
        )
        kl_loss = nn.kl_divergence_standard_normal(mean, log_variance)
        loss = nn.add(reconstruction_loss, nn.multiply(kl_loss, 0.01))
        nn.backward(loss)
        nn.sgd_update(parameters, 0.05)
        epoch_loss = epoch_loss + nn.item(loss)
    }
    last_loss = epoch_loss / len(samples)
    if epoch == 0 {
        initial_loss = last_loss
    }
}

print("VAE train initial loss:", initial_loss)
print("VAE train final loss:", last_loss)
print("VAE loss decreased:", last_loss < initial_loss)
