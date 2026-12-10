import nn

memories = [[1, 1, 1, -1]]
weights = nn.hopfield_store(memories)
noisy = [1, 1, -1, -1]
result = nn.hopfield_recall(noisy, weights, 8)

print("Hopfield recalled:", result[0])
print("Hopfield energy:", result[1])
