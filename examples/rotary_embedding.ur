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

print("RoPE query shape:", nn.shape(rotated_query))
print("RoPE key shape:", nn.shape(rotated_key))
