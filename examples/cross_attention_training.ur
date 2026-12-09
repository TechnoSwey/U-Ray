// Train a query/context model with key and query padding masks.
import nn

nn.rand_seed(811)
model = nn.sequential([
    nn.transformer_decoder_block(4, 3, 2, 8, 0.0, true),
    nn.linear_layer(4, 2)
])

queries = [
    [[0.1, 0.2, -0.1, 0.4], [0.5, -0.2, 0.3, 0.7]],
    [[-0.3, 0.6, 0.1, 0.2], [0.2, 0.4, -0.5, 0.3]]
]
contexts = [
    [[0.2, -0.1, 0.3], [0.5, 0.6, -0.2], [0.0, 0.0, 0.0]],
    [[0.4, 0.2, -0.3], [-0.1, 0.5, 0.6], [0.0, 0.0, 0.0]]
]
targets = [
    [[1.0, 0.0], [0.0, 1.0]],
    [[0.0, 1.0], [0.0, 0.0]]
]
key_masks = [[false, false, true], [false, false, true]]
query_masks = [[false, false], [false, true]]

history = nn.train_cross_attention_layers(
    model, queries, contexts, targets, 2, 0.01, 2,
    "cce", "adam", false, key_masks, query_masks
)
evaluation = nn.evaluate_cross_attention_layers(
    model, queries, contexts, targets, "cce", key_masks, query_masks
)
predictions = nn.predict_cross_attention_layers(
    model, queries, contexts, 2, key_masks, query_masks
)

print("Training loss:", history[1])
print("Evaluation:", evaluation[0], evaluation[1])
print("Masked query probabilities:", predictions[1][1])
