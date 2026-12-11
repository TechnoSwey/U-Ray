import nn

decoder = nn.sequential([
    nn.embedding_layer(10, 4),
    nn.positional_encoding_layer(6, 4),
    nn.transformer_block(4, 2, 8, 0.0, true, true),
    nn.linear_layer(4, 5)
])

step0 = nn.transformer_decoder_step(
    decoder,
    [1, 4],
    [true, true]
)
step1 = nn.transformer_decoder_step(
    decoder,
    [2, 0],
    step0["cache"],
    [true, false]
)
step2 = nn.transformer_decoder_step(
    decoder,
    [3, 5],
    step1["cache"],
    [true, true]
)

print("Variable decode output shape:", nn.shape(step2["output"]))
print("Per-example decode positions:", step2["cache"]["positions"])
print(
    "Per-example KV lengths:",
    step2["cache"]["attention_caches"][0]["lengths"]
)
