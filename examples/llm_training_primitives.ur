import nn

corpus = [
    "small language models learn repeated patterns",
    "language models predict the next token"
]
tokenizer = nn.bpe_train(corpus, 280, 1, ["<bos>", "<eos>"])
text = "<bos> language models learn <eos>"
token_ids = nn.bpe_encode(tokenizer, text)
print("BPE IDs:", token_ids)
print("Decoded:", nn.bpe_decode(tokenizer, token_ids))
nn.bpe_save(tokenizer, "llm-bpe-tokenizer.json")

sequences = [
    nn.bpe_encode(tokenizer, "<bos> small language models learn <eos>"),
    nn.bpe_encode(tokenizer, "<bos> language models predict the next token <eos>")
]
batch = nn.causal_lm_batch(sequences, tokenizer["vocab_size"])
sequence_length = len(batch["input_ids"][0])
nn.rand_seed(941)
model = nn.sequential([
    nn.embedding_layer(tokenizer["vocab_size"], 4),
    nn.positional_encoding_layer(sequence_length, 4),
    nn.transformer_block(4, 2, 8, 0.0, true, true),
    nn.linear_layer(4, tokenizer["vocab_size"])
])
adam_state = nn.adam_state_init(model)
options = {
    "accumulation_steps": 2,
    "max_grad_norm": 1.0,
    "adam_state": adam_state
}
history = nn.train_layers(
    model, batch["input_ids"], batch["target_ids"],
    1, 0.01, 1, "token_cce", "adam", false,
    [sequence_length], options, batch["sequence_lengths"]
)
nn.adam_checkpoint_save(model, adam_state, "llm-adam-checkpoint.json")
restored = nn.adam_checkpoint_load("llm-adam-checkpoint.json")
print("Training loss:", history[0])
print("Adam step after restore:", restored["optimizer_state"]["step"])
