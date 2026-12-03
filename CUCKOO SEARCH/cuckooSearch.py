import numpy as np

np.random.seed(42)

field = np.array([50, 50])
lower = np.array([0, 0])
upper = np.array([100, 100])

n_nests = 20
iterations = 100
pa = 0.25
step_size = 5

def groundwater(x, y):
    return 100 - ((x - 70)**2 + (y - 30)**2) / 100

def fitness(point):
    x, y = point

    water = max(groundwater(x, y), 0)

    cost = 1 + 0.01 * np.sqrt(x**2 + y**2)

    distance = np.sqrt(
        (x - field[0])**2 + (y - field[1])**2
    )

    return water / (1 + 0.5 * cost + 0.02 * distance)

nests = np.random.uniform(lower, upper, (n_nests, 2))

scores = np.array([fitness(nest) for nest in nests])

best_index = np.argmax(scores)
best_nest = nests[best_index].copy()
best_score = scores[best_index]

for iteration in range(iterations):

    for i in range(n_nests):

        new_nest = nests[i] + step_size * np.random.randn(2)

        new_nest = np.clip(new_nest, lower, upper)

        new_score = fitness(new_nest)

        j = np.random.randint(n_nests)

        if new_score > scores[j]:
            nests[j] = new_nest
            scores[j] = new_score

    for i in range(n_nests):

        if np.random.rand() < pa:

            nests[i] = np.random.uniform(lower, upper, 2)

            scores[i] = fitness(nests[i])

    best_index = np.argmax(scores)

    if scores[best_index] > best_score:

        best_score = scores[best_index]
        best_nest = nests[best_index].copy()

print("Optimal Borewell Location:")
print("X Coordinate:", round(best_nest[0], 2))
print("Y Coordinate:", round(best_nest[1], 2))
print("Best Fitness:", round(best_score, 4))
