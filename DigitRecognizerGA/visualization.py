"""
visualization.py — Live Training Plots & Charts
=================================================

Provides matplotlib-based visualizations embedded in the
CustomTkinter GUI for real-time training monitoring.

Charts:
    1. Fitness vs Generation (best + average)
    2. Accuracy vs Generation
    3. Loss vs Generation
    4. Confusion Matrix
    5. Probability Histogram (per-class prediction)
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from typing import List, Optional


# ──────────────────────────────────────────
# Color Palette (matching dark theme)
# ──────────────────────────────────────────
COLORS = {
    'bg': '#1a1a2e',
    'surface': '#16213e',
    'accent1': '#e94560',       # Red-pink
    'accent2': '#0f3460',       # Dark blue
    'accent3': '#53d769',       # Green
    'accent4': '#ffd60a',       # Yellow
    'text': '#e0e0e0',
    'grid': '#2a2a4a',
    'line_best': '#e94560',
    'line_avg': '#ffd60a',
    'line_acc': '#53d769',
    'line_loss': '#ff6b6b',
    'bar_colors': [
        '#e94560', '#0f3460', '#53d769', '#ffd60a', '#ff6b6b',
        '#45b7d1', '#96ceb4', '#ff9f43', '#a55eea', '#6c5ce7'
    ],
}


def setup_dark_style():
    """Apply a dark theme to matplotlib plots."""
    plt.rcParams.update({
        'figure.facecolor': COLORS['bg'],
        'axes.facecolor': COLORS['surface'],
        'axes.edgecolor': COLORS['grid'],
        'axes.labelcolor': COLORS['text'],
        'text.color': COLORS['text'],
        'xtick.color': COLORS['text'],
        'ytick.color': COLORS['text'],
        'grid.color': COLORS['grid'],
        'grid.alpha': 0.3,
        'font.size': 9,
        'axes.titlesize': 11,
        'axes.labelsize': 9,
    })


class TrainingPlots:
    """
    Manages live training charts embedded in the GUI.

    Creates a 2×2 grid of subplots:
        [Fitness vs Gen]    [Accuracy vs Gen]
        [Loss vs Gen]       [Confusion Matrix]
    """

    def __init__(self, master_frame):
        """
        Parameters
        ----------
        master_frame : ctk widget
            The parent frame where the plots are embedded.
        """
        setup_dark_style()

        self.fig = Figure(figsize=(9, 6), dpi=90)
        self.fig.set_facecolor(COLORS['bg'])

        # Create 2×2 grid of subplots
        self.ax_fitness = self.fig.add_subplot(2, 2, 1)
        self.ax_accuracy = self.fig.add_subplot(2, 2, 2)
        self.ax_loss = self.fig.add_subplot(2, 2, 3)
        self.ax_confusion = self.fig.add_subplot(2, 2, 4)

        self.fig.tight_layout(pad=2.5)

        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=master_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill='both', expand=True)

        self._init_plots()

    def _init_plots(self):
        """Initialize empty plots with labels and styling."""
        # Fitness plot
        self.ax_fitness.set_title('Fitness vs Generation', fontweight='bold')
        self.ax_fitness.set_xlabel('Generation')
        self.ax_fitness.set_ylabel('Fitness')
        self.ax_fitness.grid(True, alpha=0.3)

        # Accuracy plot
        self.ax_accuracy.set_title('Accuracy vs Generation', fontweight='bold')
        self.ax_accuracy.set_xlabel('Generation')
        self.ax_accuracy.set_ylabel('Accuracy (%)')
        self.ax_accuracy.grid(True, alpha=0.3)

        # Loss plot
        self.ax_loss.set_title('Loss vs Generation', fontweight='bold')
        self.ax_loss.set_xlabel('Generation')
        self.ax_loss.set_ylabel('Cross-Entropy Loss')
        self.ax_loss.grid(True, alpha=0.3)

        # Confusion matrix (initially empty)
        self.ax_confusion.set_title('Best Accuracy Progress', fontweight='bold')
        self.ax_confusion.grid(True, alpha=0.3)

        self.canvas.draw()

    def update(self,
               best_fitness_history: List[float],
               avg_fitness_history: List[float],
               accuracy_history: List[float],
               loss_history: List[float]) -> None:
        """
        Update all plots with new data.

        Called after each generation during training.
        """
        generations = list(range(1, len(best_fitness_history) + 1))

        # ── Fitness Plot ──
        self.ax_fitness.clear()
        self.ax_fitness.set_title('Fitness vs Generation', fontweight='bold')
        self.ax_fitness.plot(generations, best_fitness_history,
                            color=COLORS['line_best'], linewidth=2,
                            label='Best', marker='', markersize=3)
        self.ax_fitness.plot(generations, avg_fitness_history,
                            color=COLORS['line_avg'], linewidth=1.5,
                            label='Average', alpha=0.7)
        self.ax_fitness.set_xlabel('Generation')
        self.ax_fitness.set_ylabel('Fitness')
        self.ax_fitness.legend(fontsize=8, loc='lower right')
        self.ax_fitness.grid(True, alpha=0.3)

        # ── Accuracy Plot ──
        self.ax_accuracy.clear()
        self.ax_accuracy.set_title('Accuracy vs Generation', fontweight='bold')
        acc_pct = [a * 100 for a in accuracy_history]
        self.ax_accuracy.plot(generations, acc_pct,
                             color=COLORS['line_acc'], linewidth=2,
                             marker='', markersize=3)
        self.ax_accuracy.set_xlabel('Generation')
        self.ax_accuracy.set_ylabel('Accuracy (%)')
        self.ax_accuracy.grid(True, alpha=0.3)
        if acc_pct:
            self.ax_accuracy.set_ylim(bottom=max(0, min(acc_pct) - 5),
                                      top=min(100, max(acc_pct) + 5))

        # ── Loss Plot ──
        self.ax_loss.clear()
        self.ax_loss.set_title('Loss vs Generation', fontweight='bold')
        self.ax_loss.plot(generations, loss_history,
                         color=COLORS['line_loss'], linewidth=2,
                         marker='', markersize=3)
        self.ax_loss.set_xlabel('Generation')
        self.ax_loss.set_ylabel('Cross-Entropy Loss')
        self.ax_loss.grid(True, alpha=0.3)

        # ── Accuracy Progress (bottom-right) ──
        self.ax_confusion.clear()
        self.ax_confusion.set_title('Evolution Progress', fontweight='bold')
        if len(accuracy_history) >= 2:
            # Show rolling best accuracy
            rolling_best = np.maximum.accumulate(accuracy_history)
            rolling_pct = [r * 100 for r in rolling_best]
            self.ax_confusion.fill_between(generations, rolling_pct,
                                           alpha=0.3, color=COLORS['accent3'])
            self.ax_confusion.plot(generations, rolling_pct,
                                  color=COLORS['accent3'], linewidth=2,
                                  label='Best So Far')
            self.ax_confusion.set_xlabel('Generation')
            self.ax_confusion.set_ylabel('Best Accuracy (%)')
            self.ax_confusion.legend(fontsize=8, loc='lower right')
        self.ax_confusion.grid(True, alpha=0.3)

        self.fig.tight_layout(pad=2.5)

        try:
            self.canvas.draw_idle()
        except Exception:
            pass


class ProbabilityHistogram:
    """
    Bar chart showing per-class prediction probabilities.

    Displayed in the prediction panel after the user draws a digit.
    """

    def __init__(self, master_frame):
        setup_dark_style()

        self.fig = Figure(figsize=(3.5, 2.8), dpi=90)
        self.fig.set_facecolor(COLORS['bg'])
        self.ax = self.fig.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.fig, master=master_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill='both', expand=True, padx=5, pady=5)

        self._init_plot()

    def _init_plot(self):
        self.ax.set_title('Class Probabilities', fontweight='bold', fontsize=10)
        self.ax.set_xlabel('Digit')
        self.ax.set_ylabel('Probability')
        self.canvas.draw()

    def update(self, probabilities: np.ndarray, predicted_class: int = -1) -> None:
        """
        Update the histogram with new prediction probabilities.

        Parameters
        ----------
        probabilities : np.ndarray, shape (10,)
            Probability for each digit class.
        predicted_class : int
            The predicted digit (highlighted in the chart).
        """
        self.ax.clear()

        # Display Top 10 predictions to avoid clutter
        top_indices = np.argsort(probabilities)[::-1][:10]
        top_probs = probabilities[top_indices] * 100

        try:
            from dataset import get_class_mapping
            class_map = get_class_mapping()
        except ImportError:
            class_map = {i: str(i) for i in range(len(probabilities))}

        labels = [class_map.get(idx, str(idx)) for idx in top_indices]
        
        colors = []
        for idx in top_indices:
            if idx == predicted_class:
                colors.append(COLORS['accent1'])  # Highlight predicted class
            else:
                colors.append(COLORS['accent2'])

        x_pos = np.arange(len(top_indices))
        bars = self.ax.bar(x_pos, top_probs, color=colors,
                          edgecolor='none', width=0.7)

        self.ax.set_title('Top 10 Class Probabilities', fontweight='bold', fontsize=10)
        self.ax.set_xlabel('Character Class')
        self.ax.set_ylabel('Probability (%)')
        self.ax.set_xticks(x_pos)
        self.ax.set_xticklabels(labels)
        self.ax.set_ylim(0, max(105, float(np.max(top_probs)) + 10) if np.max(top_probs) > 0 else 105)
        self.ax.grid(True, axis='y', alpha=0.3)

        # Add value labels on bars
        for bar, prob in zip(bars, top_probs):
            if prob > 0.1:
                self.ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                           f'{prob:.1f}%', ha='center', va='bottom',
                           fontsize=7, color=COLORS['text'])

        self.fig.tight_layout(pad=1.5)

        try:
            self.canvas.draw_idle()
        except Exception:
            pass


def create_confusion_matrix(y_true: np.ndarray,
                            y_pred: np.ndarray,
                            num_classes: int = 47) -> np.ndarray:
    """
    Compute a confusion matrix.

    confusion[i][j] = number of samples with true label i
                      that were predicted as label j.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,)
        True integer labels.
    y_pred : np.ndarray, shape (N,)
        Predicted integer labels.

    Returns
    -------
    np.ndarray, shape (num_classes, num_classes)
    """
    matrix = np.zeros((num_classes, num_classes), dtype=np.int32)
    for true, pred in zip(y_true.astype(int), y_pred.astype(int)):
        matrix[true][pred] += 1
    return matrix
