import nn

decoder = nn.sequential([
    nn.embedding_layer(10, 4),
    nn.positional_encoding_layer(8, 4),
    nn.transformer_decoder_block(4, 3, 2, 8, 0.0, true, true),
    nn.linear_layer(4, 5)
])

contexts = [
    [[0.2, -0.1, 0.3], [0.5, 0.6, -0.2]],
    [[0.4, 0.2, -0.3], [-0.1, 0.5, 0.6]]
]
context_mask = [[false, false], [false, true]]

step0 = nn.encoder_decoder_step(
    decoder, [1, 4], contexts, context_mask, [true, true]
)
step1 = nn.encoder_decoder_step(
    decoder, [2, 0], contexts, context_mask, step0["cache"], [true, false]
)
step2 = nn.encoder_decoder_step(
    decoder, [3, 5], contexts, context_mask, step1["cache"], [true, true]
)

print("Encoder-decoder output shape:", nn.shape(step2["output"]))
print("Per-example positions:", step2["cache"]["positions"])
print(
    "Self-attention KV lengths:",
    step2["cache"]["block_caches"][0]["self_cache"]["lengths"]
)
