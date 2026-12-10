import nn

patterns = [
    [1, 1, 0, 0], [1, 1, 0, 1],
    [0, 0, 1, 1], [0, 1, 1, 1]
]
prototypes = []

for index in range(len(patterns)) {
    result = nn.art1_step(patterns[index], prototypes, 0.5)
    prototypes = result[0]
    print("ART1 category:", result[1])
}

print("ART1 prototypes:", prototypes)
