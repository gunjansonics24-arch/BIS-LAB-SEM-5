import random
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)

X = np.array([
    [2, 60, 50],
    [3, 65, 55],
    [4, 70, 60],
    [5, 75, 65],
    [6, 80, 70],
    [7, 85, 75],
    [8, 90, 80],
    [9, 95, 85],
    [10, 98, 90]
])

Y = np.array([40, 46, 52, 58, 64, 70, 76, 82, 87])

functions = ['+', '-', '*', '/']
terminals = ['H', 'A', 'M', '1', '2', '3', '5', '10']

POPULATION_SIZE = 100
GENERATIONS = 200
MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8

HEAD = 7
TAIL = HEAD + 1
GENE_LENGTH = HEAD + TAIL

def create_chromosome():

    head = [
        random.choice(functions + terminals)
        for _ in range(HEAD)
    ]

    tail = [
        random.choice(terminals)
        for _ in range(TAIL)
    ]

    return head + tail

def decode(chromosome):

    root = [chromosome[0], []]
    queue = [root]
    index = 1

    while queue:

        node = queue.pop(0)

        if node[0] in functions:

            for _ in range(2):

                child = [chromosome[index], []]
                node[1].append(child)
                queue.append(child)
                index += 1

    return root

def evaluate(node, H, A, M):

    symbol, children = node

    if symbol == 'H':
        return H

    if symbol == 'A':
        return A

    if symbol == 'M':
        return M

    if symbol not in functions:
        return float(symbol)

    left = evaluate(children[0], H, A, M)
    right = evaluate(children[1], H, A, M)

    if symbol == '+':
        return left + right

    if symbol == '-':
        return left - right

    if symbol == '*':
        return left * right

    if symbol == '/':
        return left / right if abs(right) > 0.0001 else 1

def expression(node):

    symbol, children = node

    if not children:
        return symbol

    return (
        "(" + expression(children[0])
        + symbol +
        expression(children[1]) + ")"
    )

def fitness(chromosome):

    tree = decode(chromosome)

    predictions = np.array([
        evaluate(tree, H, A, M)
        for H, A, M in X
    ])

    return np.mean((Y - predictions) ** 2)

def mutation(chromosome):

    child = chromosome.copy()

    for i in range(GENE_LENGTH):

        if random.random() < MUTATION_RATE:

            if i < HEAD:
                child[i] = random.choice(
                    functions + terminals
                )
            else:
                child[i] = random.choice(terminals)

    return child

def crossover(parent1, parent2):

    if random.random() < CROSSOVER_RATE:

        point = random.randint(1, GENE_LENGTH - 1)

        return parent1[:point] + parent2[point:]

    return parent1.copy()

population = [
    create_chromosome()
    for _ in range(POPULATION_SIZE)
]

convergence = []

for generation in range(GENERATIONS):

    population.sort(key=fitness)

    best = population[0]
    convergence.append(fitness(best))

    new_population = [best.copy()]

    while len(new_population) < POPULATION_SIZE:

        parent1 = random.choice(population[:20])
        parent2 = random.choice(population[:20])

        child = crossover(parent1, parent2)
        child = mutation(child)

        new_population.append(child)

    population = new_population

best = min(population, key=fitness)
tree = decode(best)

predictions = np.array([
    evaluate(tree, H, A, M)
    for H, A, M in X
])

print("Best Chromosome:", best)
print("Best Expression:", expression(tree))
print("Mean Squared Error:", round(fitness(best), 4))

print("\nActual Marks:", Y)
print("Predicted Marks:", np.round(predictions, 2))

H = 7
A = 85
M = 78

predicted_marks = evaluate(tree, H, A, M)

print("\nNew Student Performance")
print("Study Hours:", H)
print("Attendance:", A, "%")
print("Previous Marks:", M)
print("Predicted Marks:", round(predicted_marks, 2))

plt.figure(figsize=(8, 5))
plt.plot(Y, marker='o', label="Actual Marks")
plt.plot(predictions, marker='s', label="Predicted Marks")
plt.xlabel("Student")
plt.ylabel("Marks")
plt.title("Student Performance Modelling using GEA")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(convergence)
plt.xlabel("Generation")
plt.ylabel("Mean Squared Error")
plt.title("GEA Convergence")
plt.grid()
plt.show()
