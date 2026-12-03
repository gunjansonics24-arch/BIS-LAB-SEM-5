import numpy as np
import random

random.seed(42)
np.random.seed(42)

distance = np.array([
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0]
])

n_cities = len(distance)
n_ants = 10
n_iterations = 100

alpha = 1
beta = 2
evaporation = 0.5
Q = 100

pheromone = np.ones((n_cities, n_cities))
heuristic = np.zeros_like(distance, dtype=float)

for i in range(n_cities):
    for j in range(n_cities):
        if i != j:
            heuristic[i][j] = 1 / distance[i][j]

best_tour = None
best_distance = float("inf")

for iteration in range(n_iterations):

    all_tours = []
    all_lengths = []

    for ant in range(n_ants):

        start = random.randrange(n_cities)
        tour = [start]

        unvisited = list(range(n_cities))
        unvisited.remove(start)

        while unvisited:

            current = tour[-1]
            probabilities = []

            for city in unvisited:

                value = (
                    pheromone[current][city] ** alpha
                ) * (
                    heuristic[current][city] ** beta
                )

                probabilities.append(value)

            total = sum(probabilities)

            probabilities = [
                p / total for p in probabilities
            ]

            next_city = random.choices(
                unvisited,
                weights=probabilities,
                k=1
            )[0]

            tour.append(next_city)
            unvisited.remove(next_city)

        tour.append(start)

        length = sum(
            distance[tour[i]][tour[i + 1]]
            for i in range(len(tour) - 1)
        )

        all_tours.append(tour)
        all_lengths.append(length)

        if length < best_distance:

            best_distance = length
            best_tour = tour.copy()

    pheromone *= (1 - evaporation)

    for tour, length in zip(all_tours, all_lengths):

        deposit = Q / length

        for i in range(len(tour) - 1):

            a = tour[i]
            b = tour[i + 1]

            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

print("Best tour:", best_tour)
print("Shortest distance:", best_distance)
