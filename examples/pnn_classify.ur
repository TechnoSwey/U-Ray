import nn

prototypes = [
    [0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]
]
labels = [0, 1, 0, 1]
query = [0.05, 0.05]
probabilities = nn.pnn_predict(query, prototypes, labels, 0.3, 2)
predicted_class = 0
if probabilities[1] > probabilities[0] {
    predicted_class = 1
}

print("PNN probabilities:", probabilities)
print("PNN predicted class:", predicted_class)
