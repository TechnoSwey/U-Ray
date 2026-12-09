// Incremental encoder-decoder inference with one self-attention cache per block.
import nn

nn.rand_seed(813)
model = nn.sequential([
    nn.embedding_layer(9, 4),
    nn.positional_encoding_layer(8, 4),
    nn.transformer_decoder_block(4, 3, 2, 8, 0.0, true),
    nn.transformer_decoder_block(4, 3, 2, 8, 0.0, true),
    nn.linear_layer(4, 5)
])
encoder_context = [
    [0.2, -0.1, 0.3],
    [0.5, 0.6, -0.2],
    [0.0, 0.0, 0.0]
]
context_mask = [false, false, true]
tokens = [1, 3, 4, 0]

step0 = nn.encoder_decoder_step(
    model, tokens[0], encoder_context, context_mask
)
step1 = nn.encoder_decoder_step(
    model, tokens[1], encoder_context, context_mask, step0["cache"]
)
step2 = nn.encoder_decoder_step(
    model, tokens[2], encoder_context, context_mask, step1["cache"]
)
step3 = nn.encoder_decoder_step(
    model, tokens[3], encoder_context, context_mask, step2["cache"]
)

print("Decoder position:", step3["cache"]["position"])
print("Self-attention caches:", len(step3["cache"]["block_caches"]))
print("Last logits shape:", nn.shape(step3["output"]))
