import nn

context_length = 16
epochs = 3
batch_size = 2
learning_rate = 0.003
weight_decay = 0.01
corpus = nn.load_text("tiny_gpt_corpus.txt")
tokenizer = nn.bpe_train(
    corpus, 288, 2, ["<bos>", "<eos>"]
)
nn.bpe_save(tokenizer, "gpt-streaming-tokenizer.json")

train_data = nn.streaming_causal_lm_dataset(
    "tiny_gpt_corpus.txt", tokenizer, context_length, 0.15, "train"
)
validation_data = nn.streaming_causal_lm_dataset(
    "tiny_gpt_corpus.txt", tokenizer, context_length, 0.15, "validation"
)

nn.rand_seed(1938)
model = nn.sequential([
    nn.embedding_layer(tokenizer["vocab_size"], 16),
    nn.positional_encoding_layer(context_length, 16),
    nn.transformer_block(16, 4, 32, 0.0, true, true),
    nn.linear_layer(16, tokenizer["vocab_size"])
])
adamw_state = nn.adam_state_init(model, "adamw", weight_decay)
training_options = {
    "adam_state": adamw_state,
    "weight_decay": weight_decay,
    "accumulation_steps": 2,
    "max_grad_norm": 1.0,
    "gradient_checkpointing": true
}

history = nn.train_streaming_causal_lm(
    model, train_data, epochs, learning_rate, batch_size,
    "adamw", false, training_options
)
validation_metrics = nn.evaluate_streaming_causal_lm(
    model, validation_data, batch_size
)
nn.adam_checkpoint_save(
    model, adamw_state, "gpt-streaming-checkpoint.json"
)
print("Streaming epoch losses:", history)
print("Streaming validation loss:", validation_metrics[0])
print("Streaming validation token accuracy:", validation_metrics[1])
print("Streaming optimizer step:", adamw_state["step"])
