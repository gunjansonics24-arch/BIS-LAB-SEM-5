import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

np.random.seed(42)

rows = 20
cols = 20
iterations = 10

grid = np.random.choice(
    [0, 1, 2],
    size=(rows, cols),
    p=[0.75, 0.20, 0.05]
)

grid[8:12, 8:12] = 1

initial_grid = grid.copy()

def count_neighbors(grid, x, y):

    count = 0

    for i in range(-1, 2):
        for j in range(-1, 2):

            if i == 0 and j == 0:
                continue

            nx = x + i
            ny = y + j

            if 0 <= nx < rows and 0 <= ny < cols:

                if grid[nx][ny] == 1:
                    count += 1

    return count

urban_growth = [np.sum(grid == 1)]

for iteration in range(iterations):

    new_grid = grid.copy()

    for i in range(rows):
        for j in range(cols):

            if grid[i][j] == 0:

                neighbors = count_neighbors(grid, i, j)

                if neighbors >= 3:
                    new_grid[i][j] = 1

    grid = new_grid

    urban_cells = np.sum(grid == 1)
    urban_growth.append(urban_cells)

    print("Iteration:", iteration + 1,
          "Urban cells:", urban_cells)

initial_urban = np.sum(initial_grid == 1)
final_urban = np.sum(grid == 1)

print("\nURBAN GROWTH ANALYSIS")
print("Initial urban cells:", initial_urban)
print("Final urban cells:", final_urban)
print("Newly developed cells:", final_urban - initial_urban)

print("Urban growth percentage:",
      round((final_urban - initial_urban)
            / initial_urban * 100, 2), "%")

cmap = ListedColormap(["green", "gray", "blue"])

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(initial_grid, cmap=cmap, vmin=0, vmax=2)
plt.title("Initial Urban Land Use")

plt.subplot(1, 2, 2)
plt.imshow(grid, cmap=cmap, vmin=0, vmax=2)
plt.title("Urban Land Use After Growth")

plt.show()

plt.figure(figsize=(8, 5))
plt.plot(range(iterations + 1), urban_growth, marker="o")
plt.xlabel("Iterations")
plt.ylabel("Number of Urban Cells")
plt.title("Urban Growth Over Time")
plt.grid()
plt.show()
