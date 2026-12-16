import nn

corpus = [
    "small language models learn repeated patterns",
    "language models predict the next token"
]
tokenizer = nn.bpe_train(corpus, 280, 1)
text = "language models learn"
token_ids = nn.bpe_encode(tokenizer, text)
print("BPE IDs:", token_ids)
print("Decoded:", nn.bpe_decode(tokenizer, token_ids))
nn.bpe_save(tokenizer, "llm-bpe-tokenizer.json")

nn.rand_seed(941)
model = nn.sequential([
    nn.linear_layer(2, 2)
])
adam_state = nn.adam_state_init(model)
options = {
    "accumulation_steps": 2,
    "max_grad_norm": 1.0,
    "adam_state": adam_state
}
X = [[0.2, 0.8], [0.9, -0.3], [-0.7, 0.4], [0.1, -0.5]]
Y = [[0.0, 1.0], [1.0, 0.0], [0.2, -0.1], [-0.3, 0.7]]
history = nn.train_layers(
    model, X, Y, 1, 0.01, 2, "mse", "adam", false, [2], options
)
nn.adam_checkpoint_save(model, adam_state, "llm-adam-checkpoint.json")
restored = nn.adam_checkpoint_load("llm-adam-checkpoint.json")
print("Training loss:", history[0])
print("Adam step after restore:", restored["optimizer_state"]["step"])
