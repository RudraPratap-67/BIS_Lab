
import random
import matplotlib.pyplot as plt

# Problem data
exams = [
    "Mathematics", "DBMS", "Operating Systems",
    "Computer Networks", "Software Engineering",
    "Artificial Intelligence", "Machine Learning", "Python"
]

students = {
    "Mathematics": ["S1", "S2", "S3", "S4"],
    "DBMS": ["S1", "S2", "S5"],
    "Operating Systems": ["S2", "S3", "S6"],
    "Computer Networks": ["S1", "S4", "S7"],
    "Software Engineering": ["S3", "S5", "S8"],
    "Artificial Intelligence": ["S4", "S6", "S8"],
    "Machine Learning": ["S5", "S7", "S8"],
    "Python": ["S1", "S6", "S7"]
}

NUM_EXAMS = len(exams)
POPULATION_SIZE = 100
GENERATIONS = 300
MUTATION_RATE = 0.10
ELITE_SIZE = 2


# Find conflicting exam pairs
conflict_pairs = []

for i in range(NUM_EXAMS):
    for j in range(i + 1, NUM_EXAMS):
        if set(students[exams[i]]) & set(students[exams[j]]):
            conflict_pairs.append((i, j))


# Fitness function
def fitness(chromosome):
    clashes = 0
    adjacent = 0
    spread = 0

    for i, j in conflict_pairs:
        difference = abs(chromosome[i] - chromosome[j])

        if difference == 0:
            clashes += 1
        elif difference == 1:
            adjacent += 1

        spread += difference

    return -1000 * clashes - 10 * adjacent + spread


# Genetic Algorithm
def genetic_algorithm(num_slots, seed):

    random.seed(seed)

    population = [
        [random.randint(0, num_slots - 1) for _ in range(NUM_EXAMS)]
        for _ in range(POPULATION_SIZE)
    ]

    best_solution = None
    best_fitness = float("-inf")
    history = []

    for generation in range(GENERATIONS):

        population.sort(key=fitness, reverse=True)

        if fitness(population[0]) > best_fitness:
            best_solution = population[0].copy()
            best_fitness = fitness(best_solution)

        history.append(best_fitness)

        new_population = [
            chromosome.copy()
            for chromosome in population[:ELITE_SIZE]
        ]

        while len(new_population) < POPULATION_SIZE:

            parent1 = max(
                random.sample(population, 5), key=fitness
            )

            parent2 = max(
                random.sample(population, 5), key=fitness
            )

            point = random.randint(1, NUM_EXAMS - 1)

            child = parent1[:point] + parent2[point:]

            for i in range(NUM_EXAMS):
                if random.random() < MUTATION_RATE:
                    child[i] = random.randint(0, num_slots - 1)

            new_population.append(child)

        population = new_population

        if generation % 50 == 0:
            print(
                f"Generation {generation}: "
                f"Fitness = {best_fitness}"
            )

    return best_solution, best_fitness, history


# Check clashes
def check_clashes(chromosome):
    return sum(
        chromosome[i] == chromosome[j]
        for i, j in conflict_pairs
    )


# Three test cases
test_cases = [
    ("Case 1", 5, 42),
    ("Case 2", 4, 123),
    ("Case 3", 6, 456)
]

results = []

for name, num_slots, seed in test_cases:

    print("\n==========", name, "==========")
    print("Number of Exams:", NUM_EXAMS)
    print("Number of Students:", 8)
    print("Number of Time Slots:", num_slots)

    best, score, history = genetic_algorithm(num_slots, seed)

    clashes = check_clashes(best)

    print("\nFINAL TIMETABLE")

    for slot in range(num_slots):
        print(f"\nTIME SLOT {slot + 1}:")

        for i in range(NUM_EXAMS):
            if best[i] == slot:
                print(" -", exams[i])

    print("\nPERFORMANCE")
    print("Fitness:", score)
    print("Number of Clashes:", clashes)
    print("Status:", "FEASIBLE TIMETABLE" if clashes == 0
          else "CLASHES FOUND")
    print("Best Chromosome:", best)

    results.append((name, num_slots, best, score, history))


# Visualization
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

for i, (name, slots, best, score, history) in enumerate(results):

    # Fitness convergence
    axes[0, i].plot(history, color="purple", linewidth=2)
    axes[0, i].set_title(name + " - Fitness Convergence")
    axes[0, i].set_xlabel("Generation")
    axes[0, i].set_ylabel("Best Fitness")
    axes[0, i].grid(alpha=0.4)

    # Examination timetable
    axes[1, i].scatter(
        best,
        range(NUM_EXAMS),
        c=best,
        cmap="tab10",
        s=100
    )

    for j in range(NUM_EXAMS):
        axes[1, i].text(
            best[j] + 0.04, j, exams[j], fontsize=8
        )

    axes[1, i].set_xticks(range(slots))
    axes[1, i].set_xticklabels(
        [f"Slot {s+1}" for s in range(slots)]
    )
    axes[1, i].set_yticks([])
    axes[1, i].set_title(name + " - Final Timetable")
    axes[1, i].set_xlabel("Examination Slots")
    axes[1, i].grid(axis="x", alpha=0.4)

plt.tight_layout()
plt.show()
