import numpy as np
import matplotlib.pyplot as plt
import random


class TSPGeneticAlgo:
    def __init__(self, n_cities=25):
        self.n_cities = n_cities
        self.cities = np.random.rand(n_cities, 2)
        self.pop_size = 100
        self.mutation_rate = 0.1
        self.population = [random.sample(range(n_cities), n_cities) for _ in range(self.pop_size)]

        self.absolute_best_route = None
        self.absolute_best_distance = float('inf')

    def get_distance(self, route):
        d = sum(np.linalg.norm(self.cities[route[i]] - self.cities[route[i + 1]]) for i in range(self.n_cities - 1))
        return d + np.linalg.norm(self.cities[route[-1]] - self.cities[route[0]])

    def evolve(self):
        fitness = [1 / self.get_distance(r) for r in self.population]

        current_best_idx = np.argmax(fitness)
        current_dist = 1 / fitness[current_best_idx]
        if current_dist < self.absolute_best_distance:
            self.absolute_best_distance = current_dist
            self.absolute_best_route = self.population[current_best_idx].copy()

        probs = np.array(fitness) / sum(fitness)
        new_pop = []

        for _ in range(self.pop_size):
            p1_idx, p2_idx = np.random.choice(len(self.population), 2, p=probs)
            p1, p2 = self.population[p1_idx], self.population[p2_idx]

            start, end = sorted(random.sample(range(self.n_cities), 2))
            child = [None] * self.n_cities
            child[start:end] = p1[start:end]
            pointer = 0
            for city in p2:
                if city not in child:
                    while child[pointer] is not None: pointer += 1
                    child[pointer] = city

            if random.random() < self.mutation_rate:
                idx1, idx2 = random.sample(range(self.n_cities), 2)
                child[idx1], child[idx2] = child[idx2], child[idx1]

            new_pop.append(child)

        self.population = new_pop
        return self.absolute_best_route, current_dist


algo = TSPGeneticAlgo(n_cities=25)
history = []

fig, axs = plt.subplots(1, 3, figsize=(20, 6))

initial_route = algo.population[0]
initial_dist = algo.get_distance(initial_route)

path = algo.cities[initial_route + [initial_route[0]]]
axs[0].plot(path[:, 0], path[:, 1], 'r-o', markersize=5, linewidth=1.5, alpha=0.5)
axs[0].scatter(algo.cities[:, 0], algo.cities[:, 1], c='blue', zorder=3, s=40)
axs[0].set_title(f"Початковий стан (Покоління 1)\nДистанція: {initial_dist:.4f}")
axs[0].set_xticks([]);
axs[0].set_yticks([])

print("Йде процес еволюції...")
for gen in range(1, 201):
    _, current_dist = algo.evolve()
    history.append(current_dist)

print("\nПроцес завершено. Генерація фінального звіту...")

best_path = algo.cities[algo.absolute_best_route + [algo.absolute_best_route[0]]]
axs[1].plot(best_path[:, 0], best_path[:, 1], 'g-o', markersize=6, linewidth=2.5)
axs[1].scatter(algo.cities[:, 0], algo.cities[:, 1], c='blue', zorder=3, s=50)
axs[1].set_title(f"АБСОЛЮТНИЙ РЕКОРД ЗА ВСЮ ІСТОРІЮ\nНайкоротший знайдений шлях: {algo.absolute_best_distance:.4f}",
                 color='green', fontweight='bold')
axs[1].set_xticks([]);
axs[1].set_yticks([])
plt.grid(True, linestyle='--', alpha=0.3)

axs[2].plot(history, color='purple')
axs[2].set_title("Графік динаміки: Зменшення дистанції популяції")
axs[2].set_xlabel("Покоління")
axs[2].set_ylabel("Дистанція (коротша = краща)")
axs[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()