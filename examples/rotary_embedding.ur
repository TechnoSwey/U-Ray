import nn

query = nn.tensor([
    [0.2, 0.8, -0.1, 0.4],
    [0.5, -0.3, 0.7, 0.1],
    [-0.2, 0.6, 0.3, -0.5]
])
key = nn.tensor([
    [0.1, 0.9, 0.2, -0.4],
    [-0.3, 0.4, 0.6, 0.2],
    [0.8, -0.2, -0.5, 0.3]
])
rotated_query = nn.rotary_embedding(query)
rotated_key = nn.rotary_embedding(key)
rotary_attention = nn.self_attention_layer(4, 2, true, true)
attention_output = nn.self_attention_forward(rotary_attention, query)

print("RoPE query shape:", nn.shape(rotated_query))
print("RoPE key shape:", nn.shape(rotated_key))
print("RoPE attention shape:", nn.shape(attention_output))
