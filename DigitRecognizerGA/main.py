"""
main.py — Application Entry Point
====================================

Starts the Digit Recognizer GUI application.

This application demonstrates training a neural network using
a Genetic Algorithm instead of backpropagation/gradient descent.

Usage:
    python main.py            # Launch GUI
    python main.py --test     # Quick 5-generation test run (no GUI)
"""

import sys
import os

# Add the project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_gui():
    """Launch the main GUI application."""
    from gui import DigitRecognizerApp

    app = DigitRecognizerApp()
    app.mainloop()


def run_test():
    """
    Quick test: train for 5 generations and print results.
    Useful for verifying everything works without the GUI.
    """
    print("=" * 60)
    print(" Quick Test - 5 Generation GA Training")
    print("=" * 60)

    from genetic_algorithm import GeneticAlgorithm
    from neural_network import NeuralNetwork

    print("[i] Loading EMNIST Balanced dataset...")
    try:
        from dataset import load_emnist
        X_train, y_train, y_train_onehot, X_test, y_test, y_test_onehot = load_emnist()
    except Exception as e:
        print(f"[!] Error loading dataset: {e}")
        return

    # Create GA
    ga = GeneticAlgorithm(
        architecture=[784, 128, 64, 47],
        population_size=20,
        mutation_rate=0.02,
        crossover_rate=0.8,
        batch_size=500,
        elite_fraction=0.1,
        selection_method='tournament',
        crossover_method='uniform',
        adaptive_mutation=True,
    )

    # Train for 5 generations
    best = ga.train(X_train, y_train_onehot, num_generations=5)

    # Evaluate on test set
    weights, biases = best.decode()
    nn = NeuralNetwork([784, 128, 64, 47], weights, biases)
    test_acc, test_loss = nn.evaluate(X_test, y_test_onehot)

    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Parameters:    {nn.get_total_params():,}")
    print("\n[OK] Test completed successfully!")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        run_test()
    else:
        run_gui()
