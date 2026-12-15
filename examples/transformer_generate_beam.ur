import nn

nn.rand_seed(905)
decoder = nn.sequential([
    nn.embedding_layer(12, 8),
    nn.positional_encoding_layer(12, 8),
    nn.transformer_block(8, 2, 16, 0.0, true, true),
    nn.linear_layer(8, 12)
])

generation = nn.generate_beam_tokens(
    decoder,
    [1, 3, 4],
    5,
    4,
    0,
    0.6
)

print("Beam token IDs:", generation["tokens"])
print("Finished by EOS:", generation["finished"])
print("Beam candidates:", len(generation["beams"]))
