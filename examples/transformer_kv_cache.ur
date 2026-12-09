// Incremental decoding keeps one projected K/V cache per causal block.
import nn

nn.rand_seed(617)
decoder = nn.sequential([
    nn.embedding_layer(8, 4),
    nn.positional_encoding_layer(8, 4),
    nn.transformer_block(4, 2, 8, 0.0, true),
    nn.transformer_block(4, 2, 8, 0.0, true),
    nn.linear_layer(4, 5)
])
tokens = [1, 3, 4, 0]

step0 = nn.transformer_decoder_step(decoder, tokens[0])
step1 = nn.transformer_decoder_step(decoder, tokens[1], step0["cache"])
step2 = nn.transformer_decoder_step(decoder, tokens[2], step1["cache"])
step3 = nn.transformer_decoder_step(decoder, tokens[3], step2["cache"])

print("Decoder position:", step3["cache"]["position"])
print("Block caches:", len(step3["cache"]["attention_caches"]))
print("Last logits shape:", nn.shape(step3["output"]))
