import nn

x = nn.tensor([[0.1, 0.3], [0.8, -0.4]], true)
centers = nn.tensor([[0.0, 0.0], [1.0, 1.0]], true)
features = nn.rbf_features(x, centers, 0.7)
objective = nn.reduce_sum(features)
nn.backward(objective)

print("RBF feature matrix:", features)
print("RBF feature sum:", nn.item(objective))
print("Input gradient:", nn.grad(x))
print("Center gradient:", nn.grad(centers))
