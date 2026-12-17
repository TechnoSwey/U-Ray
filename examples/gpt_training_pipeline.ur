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
nn.bpe_save(tokenizer, "gpt-training-tokenizer.json")
token_ids = nn.bpe_encode(tokenizer, "<bos>" + corpus + "<eos>")
splits = nn.causal_lm_dataset(
    token_ids, context_length, 0.15, context_length
)
train_batch = nn.causal_lm_batch(
    splits["train"], tokenizer["vocab_size"]
)
validation_batch = nn.causal_lm_batch(
    splits["validation"], tokenizer["vocab_size"]
)

nn.rand_seed(1937)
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
    "max_grad_norm": 1.0
}

best_validation_loss = 999999999.0
for epoch in range(1, epochs + 1) {
    training_history = nn.train_layers(
        model,
        train_batch["input_ids"],
        train_batch["target_ids"],
        1,
        learning_rate,
        batch_size,
        "token_cce",
        "adamw",
        false,
        [context_length],
        training_options,
        train_batch["sequence_lengths"]
    )
    validation_metrics = nn.evaluate_layers(
        model,
        validation_batch["input_ids"],
        validation_batch["target_ids"],
        "token_cce",
        [context_length],
        validation_batch["sequence_lengths"]
    )
    print("Epoch:", epoch)
    print("  Train loss:", training_history[0])
    print("  Validation loss:", validation_metrics[0])
    print("  Validation token accuracy:", validation_metrics[1])
    if validation_metrics[0] < best_validation_loss {
        best_validation_loss = validation_metrics[0]
        nn.adam_checkpoint_save(
            model, adamw_state, "gpt-training-checkpoint.json"
        )
    }
}

best = nn.adam_checkpoint_load("gpt-training-checkpoint.json")
prompt = nn.bpe_encode(tokenizer, "<bos>The ")
eos_token = 256 + len(tokenizer["merges"]) + 1
generation = nn.generate_tokens(
    best["model"], prompt, 8, eos_token, 0.0
)
print("Best checkpoint optimizer:", best["optimizer_state"]["kind"])
print("Best checkpoint step:", best["optimizer_state"]["step"])
print("Prompt:", nn.bpe_decode(tokenizer, prompt))
print("Generated token IDs:", generation["tokens"])
