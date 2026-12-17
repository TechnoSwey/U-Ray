import nn

// U-GPT base: 16 decoder blocks, width 768, 12 heads, FFN 3072.
// With an 8192-token vocabulary and untied embeddings this is 125,997,056
// trainable parameters. RoPE supplies positions; the U-Ray block currently
// uses ReLU in its feed-forward network.
data_dir = "../data/russian_pd"
tokenizer = nn.bpe_load(data_dir + "/tokenizer.json")
checkpoint_path = data_dir + "/u-gpt-125m-adamw.npz"
shard_count = 128
context_length = 512
batch_size = 1
accumulation_steps = 16
learning_rate = 0.0003
weight_decay = 0.1
resume_training = false

nn.rand_seed(1938)
layers = [nn.embedding_layer(tokenizer["vocab_size"], 768)]
for block_index in range(16) {
    push(
        layers,
        nn.transformer_block(768, 12, 3072, 0.0, true, true)
    )
}
push(layers, nn.linear_layer(768, tokenizer["vocab_size"]))
model = nn.sequential(layers)
parameter_count = nn.parameter_count(model)
print("U-GPT trainable parameters:", parameter_count)
print("Tokenizer vocabulary:", tokenizer["vocab_size"])
print("Context length:", context_length)

adamw_state = nn.adam_state_init(model, "adamw", weight_decay)
next_shard = 0
if resume_training {
    checkpoint = nn.adam_checkpoint_load_binary(model, checkpoint_path)
    adamw_state = checkpoint["optimizer_state"]
    next_shard = checkpoint["metadata"]["next_shard"]
    print("Resuming at data shard:", next_shard)
}

training_options = {
    "adam_state": adamw_state,
    "weight_decay": weight_decay,
    "accumulation_steps": accumulation_steps,
    "max_grad_norm": 1.0,
    "gradient_checkpointing": true,
    "mixed_precision": "float16",
    "loss_scale": 128.0
}

for shard_index in range(next_shard, shard_count) {
    shard_path = (
        data_dir + "/train-" + str(shard_index) + ".txt"
    )
    train_data = nn.streaming_causal_lm_dataset(
        shard_path, tokenizer, context_length, 0.0, "train", context_length
    )
    train_history = nn.train_streaming_causal_lm(
        model, train_data, 1, learning_rate, batch_size,
        "adamw", true, training_options
    )
    checkpoint_metadata = {
        "next_shard": shard_index + 1,
        "total_shards": shard_count,
        "context_length": context_length,
        "parameter_count": parameter_count
    }
    nn.adam_checkpoint_save_binary(
        model, adamw_state, checkpoint_path, checkpoint_metadata
    )
    print(
        "Saved checkpoint after shard",
        shard_index + 1,
        "of",
        shard_count,
        "loss:",
        train_history[0]
    )
}

validation_data = nn.streaming_causal_lm_dataset(
    data_dir + "/validation.txt",
    tokenizer,
    context_length,
    0.0,
    "train",
    context_length
)
validation_metrics = nn.evaluate_streaming_causal_lm(
    model, validation_data, batch_size
)
print("Validation loss:", validation_metrics[0])
print("Validation token accuracy:", validation_metrics[1])
print("Final optimizer step:", adamw_state["step"])
