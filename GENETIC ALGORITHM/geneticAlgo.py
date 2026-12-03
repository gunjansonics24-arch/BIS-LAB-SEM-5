import random

random.seed(42)

MAX_AGENTS = 50
COST_PER_AGENT = 1000
REVENUE_PER_AGENT_CAPACITY = 1800
DEMAND_LIMIT = 35

def fitness(agents):
    agents = max(1, min(MAX_AGENTS, int(agents)))
    served_capacity = min(agents, DEMAND_LIMIT)
    revenue = served_capacity * REVENUE_PER_AGENT_CAPACITY
    cost = agents * COST_PER_AGENT
    profit = revenue - cost
    return profit

POPULATION_SIZE = 20
GENERATIONS = 50
MUTATION_RATE = 0.15

population = [
    random.randint(1, MAX_AGENTS)
    for _ in range(POPULATION_SIZE)
]

for generation in range(GENERATIONS):

    population = [
        max(1, min(MAX_AGENTS, int(x)))
        for x in population
    ]

    population.sort(key=fitness, reverse=True)

    next_population = [population[0]]

    while len(next_population) < POPULATION_SIZE:

        parent1 = random.choice(population[:10])
        parent2 = random.choice(population[:10])

        child = (parent1 + parent2) // 2

        if random.random() < MUTATION_RATE:
            child += random.choice([-5, -3, -2, -1, 1, 2, 3, 5])

        child = max(1, min(MAX_AGENTS, child))
        next_population.append(child)

    population = next_population

best_agents = max(population, key=fitness)
best_profit = fitness(best_agents)

print("Optimal number of delivery agents:", best_agents)
print("Estimated daily profit: ₹", best_profit)
print("Agents reduced from 50:", MAX_AGENTS - best_agents)
