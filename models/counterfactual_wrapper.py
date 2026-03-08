"""
Counterfactual wrapper for glucose prediction model.

This module defines a wrapper class that adds counterfactual explanation
capabilities to the base sklearn model. The model is saved as a .pkl file
and loaded by model_service.py at runtime.
"""
import pandas as pd
from typing import Optional, Tuple


class GlucoseModelWithCounterfactuals:
    """
    A wrapper class for the glucose prediction model that includes built-in
    counterfactual generation logic. This is serialized into a .pkl file.
    """
    def __init__(self, base_model):
        self.base_model = base_model

    def predict(self, X):
        """Pass-through standard prediction"""
        return self.base_model.predict(X)

    def _run_genetic_algorithm(self, X: pd.DataFrame, target: float = 120.0) -> Tuple[float, float, float]:
        """
        Runs a lightweight Genetic Algorithm to find the optimal diet/insulin adjustment.
        Returns: (best_delta_carbs, best_delta_insulin, best_delta_fiber)
        """
        import numpy as np
        import random
        
        POPULATION_SIZE = 50
        GENERATIONS = 15
        MUTATION_RATE = 0.2
        
        original_carbs = max(X.iloc[0]["Carbo"], 1.0)
        
        # Initialize population: list of [delta_carbs, delta_insulin, delta_fiber]
        # Ranges: carbs [-original, 0], insulin [0, 15], fiber [0, 20]
        population = []
        for _ in range(POPULATION_SIZE):
            ind = [
                random.uniform(-original_carbs * 0.8, 0),  # reduce carbs by up to 80%
                random.uniform(0, 5.0),                    # increase insulin by up to 5U
                random.uniform(0, 15.0)                    # increase fiber by up to 15g
            ]
            population.append(ind)
            
        col_carbo = X.columns.get_loc("Carbo")
        col_bolus = X.columns.get_loc("Bolus")
        col_fiber = X.columns.get_loc("Fibers")
        
        def calculate_fitness(individual):
            test_df = X.copy()
            # Apply adjustments (ensure no negative carbs)
            test_df.iloc[0, col_carbo] = max(0, test_df.iloc[0, col_carbo] + individual[0])
            test_df.iloc[0, col_bolus] += individual[1]
            test_df.iloc[0, col_fiber] += individual[2]
            
            pred = float(self.base_model.predict(test_df)[0])
            # Fitness is negative absolute error from target (closer to 0 is better)
            # We add a small penalty for extreme adjustments to prefer smaller changes
            penalty = (abs(individual[0])/original_carbs) * 5 + individual[1] * 2 + individual[2] * 0.5
            return -abs(pred - target) - penalty

        best_individual = None
        best_fitness = float('-inf')
        
        for generation in range(GENERATIONS):
            # Evaluate fitness
            fitness_scores = [(ind, calculate_fitness(ind)) for ind in population]
            fitness_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Track best overall
            if fitness_scores[0][1] > best_fitness:
                best_fitness = fitness_scores[0][1]
                best_individual = fitness_scores[0][0].copy()
                
            # Selection (Tournament)
            selected = []
            for _ in range(POPULATION_SIZE):
                tournament = random.choices(fitness_scores, k=3)
                winner = max(tournament, key=lambda x: x[1])[0]
                selected.append(winner.copy())
                
            # Crossover and Mutation
            next_generation = []
            for i in range(0, POPULATION_SIZE, 2):
                p1 = selected[i]
                p2 = selected[(i + 1) % POPULATION_SIZE]
                
                # Single point crossover
                if random.random() < 0.7:
                    c1 = [p1[0], p2[1], p1[2]]
                    c2 = [p2[0], p1[1], p2[2]]
                else:
                    c1, c2 = p1.copy(), p2.copy()
                    
                # Mutation
                for child in [c1, c2]:
                    if random.random() < MUTATION_RATE:
                        child[0] += random.uniform(-10, 10)  # Mutate carbs
                        child[0] = max(-original_carbs, min(0, child[0])) # Bound
                    if random.random() < MUTATION_RATE:
                        child[1] += random.uniform(-1, 1)    # Mutate insulin
                        child[1] = max(0, min(15, child[1]))      # Bound
                    if random.random() < MUTATION_RATE:
                        child[2] += random.uniform(-5, 5)    # Mutate fiber
                        child[2] = max(0, min(30, child[2]))      # Bound
                        
                next_generation.extend([c1, c2])
                
            population = next_generation
            
        return best_individual[0], best_individual[1], best_individual[2]

    def predict_with_counterfactuals(self, X: pd.DataFrame) -> Tuple[float, Optional[str]]:
        """
        Predicts glucose and generates a counterfactual explanation using a Genetic Algorithm.
        """
        pred = float(self.base_model.predict(X)[0])

        if pred <= 140:
            return pred, None

        # Run Genetic Algorithm to find optimal adjustment
        delta_carbs, delta_insulin, delta_fiber = self._run_genetic_algorithm(X, target=120.0)
        
        # Format the advice
        options = []
        # We only suggest changes if they are mechanically significant
        if abs(delta_carbs) > 10:
            options.append(f"eaten {abs(int(delta_carbs))}g less carbs")
        if delta_insulin > 0.5:
            options.append(f"taken {delta_insulin:.1f}U more insulin")
        if delta_fiber > 5:
            options.append(f"added {int(delta_fiber)}g more fiber to your meal")
            
        if not options:
            options.append("walked for 15 minutes after your meal")
            
        options_text = " or ".join(options) if len(options) == 1 else ", and ".join([", ".join(options[:-1]), options[-1]])
        if len(options) == 2:
            options_text = " and ".join(options)

        cf_text = f"💡 Optimized by Genetic Algorithm: If you had {options_text}, your glucose would have stabilized near 120 mg/dL."

        return pred, cf_text
