"""
population.py — GA Population Management
==========================================

Manages the collection of chromosomes (individuals) that form
the population in the Genetic Algorithm.

Key Responsibilities:
    - Initialize a population of random chromosomes
    - Sort population by fitness
    - Apply elitism (preserve top performers)
    - Replace the non-elite portion with new offspring
    - Track population statistics (best, average, worst fitness)
"""

import numpy as np
from typing import List, Tuple
from chromosome import Chromosome


class Population:
    """
    Manages a population of chromosomes for the Genetic Algorithm.

    Parameters
    ----------
    size : int
        Number of individuals in the population.
    architecture : list of int
        Neural network layer sizes, e.g. [784, 128, 64, 10].
    elite_fraction : float
        Fraction of top individuals preserved via elitism (e.g., 0.1 = top 10%).
    """

    def __init__(self,
                 size: int,
                 architecture: List[int],
                 elite_fraction: float = 0.1):
        self.size = size
        self.architecture = architecture
        self.elite_fraction = elite_fraction
        self.generation = 0

        # Initialize the population with random chromosomes
        self.individuals: List[Chromosome] = [
            Chromosome.random(architecture, init_scale='he')
            for _ in range(size)
        ]

        # Statistics tracking
        self.best_fitness_history: List[float] = []
        self.avg_fitness_history: List[float] = []
        self.best_accuracy_history: List[float] = []
        self.best_loss_history: List[float] = []

    @property
    def elite_count(self) -> int:
        """Number of elite individuals to preserve each generation."""
        return max(1, int(self.size * self.elite_fraction))

    @property
    def best_individual(self) -> Chromosome:
        """Return the individual with the highest fitness."""
        return max(self.individuals, key=lambda c: c.fitness)

    @property
    def best_fitness(self) -> float:
        """Return the highest fitness in the current population."""
        return max(c.fitness for c in self.individuals)

    @property
    def average_fitness(self) -> float:
        """Return the average fitness of the current population."""
        fitnesses = [c.fitness for c in self.individuals]
        return float(np.mean(fitnesses))

    @property
    def worst_fitness(self) -> float:
        """Return the lowest fitness in the current population."""
        return min(c.fitness for c in self.individuals)

    @property
    def best_accuracy(self) -> float:
        """Return the highest accuracy in the current population."""
        return max(c.accuracy for c in self.individuals)

    def sort_by_fitness(self) -> None:
        """Sort population in descending order of fitness (best first)."""
        self.individuals.sort(key=lambda c: c.fitness, reverse=True)

    def get_elites(self) -> List[Chromosome]:
        """
        Return copies of the top-performing individuals.

        Elitism ensures the best solutions are never lost.
        This is critical for GA convergence because crossover
        and mutation are stochastic and can destroy good solutions.
        """
        self.sort_by_fitness()
        return [ind.copy() for ind in self.individuals[:self.elite_count]]

    def replace_population(self,
                           elites: List[Chromosome],
                           offspring: List[Chromosome]) -> None:
        """
        Replace the current population with elites + offspring.

        The new population consists of:
            1. Elite individuals (preserved unchanged from previous generation)
            2. Offspring (produced by crossover + mutation)

        Population size is maintained:
            len(elites) + len(offspring) == self.size

        Parameters
        ----------
        elites : list of Chromosome
            Top performers from the previous generation.
        offspring : list of Chromosome
            New individuals created by crossover + mutation.
        """
        self.individuals = elites + offspring

        # Trim or pad to maintain exact population size
        if len(self.individuals) > self.size:
            self.individuals = self.individuals[:self.size]
        elif len(self.individuals) < self.size:
            # Fill remaining slots with random individuals
            while len(self.individuals) < self.size:
                self.individuals.append(
                    Chromosome.random(self.architecture, init_scale='he')
                )

        self.generation += 1

    def record_statistics(self) -> dict:
        """
        Record and return current population statistics.

        Returns
        -------
        dict with keys: best_fitness, avg_fitness, best_accuracy, best_loss
        """
        self.sort_by_fitness()
        best = self.individuals[0]

        stats = {
            'generation': self.generation,
            'best_fitness': best.fitness,
            'avg_fitness': self.average_fitness,
            'worst_fitness': self.worst_fitness,
            'best_accuracy': best.accuracy,
            'best_loss': best.loss,
        }

        self.best_fitness_history.append(stats['best_fitness'])
        self.avg_fitness_history.append(stats['avg_fitness'])
        self.best_accuracy_history.append(stats['best_accuracy'])
        self.best_loss_history.append(stats['best_loss'])

        return stats

    def get_fitness_values(self) -> np.ndarray:
        """Return all fitness values as a numpy array."""
        return np.array([c.fitness for c in self.individuals])

    def __len__(self) -> int:
        return len(self.individuals)

    def __repr__(self) -> str:
        return (f"Population(size={self.size}, gen={self.generation}, "
                f"best_fit={self.best_fitness:.4f}, "
                f"avg_fit={self.average_fitness:.4f})")
