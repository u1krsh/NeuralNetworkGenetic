"""
gui.py — Modern Dark-Mode GUI with CustomTkinter
===================================================

The main application interface featuring:
    - Drawing Canvas (280×280, black brush on white, mouse + touch)
    - Prediction Panel (digit, confidence, per-class probabilities)
    - Control Buttons (Predict, Clear, Train GA, Load/Save Model)
    - Training Dashboard (live stats + embedded matplotlib plots)
    - Hyperparameter Controls (population, mutation, crossover, elitism)

Built with CustomTkinter for a modern, dark-themed appearance.
"""

import os
import sys
import threading
import time
import numpy as np
from PIL import Image, ImageDraw

import customtkinter as ctk

from neural_network import NeuralNetwork
from genetic_algorithm import GeneticAlgorithm
from chromosome import Chromosome
from preprocess import preprocess_canvas_image
from visualization import TrainingPlots, ProbabilityHistogram
from utils import (save_model, load_model, model_exists,
                   format_time, estimate_remaining_time,
                   format_percentage, get_default_model_path,
                   count_parameters)


# ──────────────────────────────────────────
# Color Constants
# ──────────────────────────────────────────
BG_DARK = "#0d1117"
BG_SURFACE = "#161b22"
BG_CARD = "#1c2333"
ACCENT_PRIMARY = "#e94560"
ACCENT_GREEN = "#53d769"
ACCENT_YELLOW = "#ffd60a"
ACCENT_BLUE = "#58a6ff"
TEXT_PRIMARY = "#e6edf3"
TEXT_SECONDARY = "#8b949e"
BORDER_COLOR = "#30363d"


class DigitRecognizerApp(ctk.CTk):
    """
    Main application window for the GA-evolved digit recognizer.
    """

    def __init__(self):
        super().__init__()

        # ── Window Configuration ──
        self.title("Neural Network Digit Recognizer — Genetic Algorithm")
        self.geometry("1360x820")
        self.minsize(1200, 750)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # ── State ──
        self.neural_network: NeuralNetwork = None
        self.ga: GeneticAlgorithm = None
        self.training_thread: threading.Thread = None
        self.is_training = False
        self.dataset_loaded = False
        self.X_train = None
        self.y_train_onehot = None
        self.X_test = None
        self.y_test = None
        self.y_test_onehot = None

        # Drawing state
        self.drawing = False
        self.last_x = None
        self.last_y = None
        self.canvas_size = 280
        self.brush_size = 16

        # PIL image for canvas capture
        self.pil_image = Image.new('RGB', (self.canvas_size, self.canvas_size), 'white')
        self.pil_draw = ImageDraw.Draw(self.pil_image)

        self._build_ui()
        self._try_autoload_model()

    # ══════════════════════════════════════════
    # UI CONSTRUCTION
    # ══════════════════════════════════════════

    def _build_ui(self):
        """Build the complete user interface."""
        # Main container
        self.main_frame = ctk.CTkFrame(self, fg_color=BG_DARK)
        self.main_frame.pack(fill='both', expand=True)

        # Title bar
        self._build_title_bar()

        # Content area (3-column layout)
        self.content_frame = ctk.CTkFrame(self.main_frame, fg_color=BG_DARK)
        self.content_frame.pack(fill='both', expand=True, padx=15, pady=(0, 15))

        self.content_frame.grid_columnconfigure(0, weight=0)  # Canvas column
        self.content_frame.grid_columnconfigure(1, weight=0)  # Prediction column
        self.content_frame.grid_columnconfigure(2, weight=1)  # Dashboard column
        self.content_frame.grid_rowconfigure(0, weight=1)

        # Left: Drawing Canvas + Controls
        self._build_canvas_panel()

        # Middle: Prediction Results
        self._build_prediction_panel()

        # Right: Training Dashboard
        self._build_dashboard_panel()

    def _build_title_bar(self):
        """Build the app title bar."""
        title_frame = ctk.CTkFrame(self.main_frame, fg_color=BG_SURFACE, height=55,
                                   corner_radius=0)
        title_frame.pack(fill='x', padx=0, pady=0)
        title_frame.pack_propagate(False)

        title_label = ctk.CTkLabel(
            title_frame,
            text="🧬  Neural Network Digit Recognizer — Genetic Algorithm",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color=TEXT_PRIMARY
        )
        title_label.pack(side='left', padx=20, pady=10)

        # Status indicator
        self.status_label = ctk.CTkLabel(
            title_frame,
            text="● Ready",
            font=ctk.CTkFont(size=13),
            text_color=ACCENT_GREEN
        )
        self.status_label.pack(side='right', padx=20)

    def _build_canvas_panel(self):
        """Build the drawing canvas section."""
        canvas_panel = ctk.CTkFrame(self.content_frame, fg_color=BG_SURFACE,
                                    corner_radius=12, border_width=1,
                                    border_color=BORDER_COLOR)
        canvas_panel.grid(row=0, column=0, sticky='ns', padx=(0, 10), pady=0)

        # Section title
        ctk.CTkLabel(
            canvas_panel,
            text="✏️  Draw a Digit",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(15, 8))

        ctk.CTkLabel(
            canvas_panel,
            text="Draw a single digit (0–9) below",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_SECONDARY
        ).pack(padx=15, pady=(0, 10))

        # Canvas wrapper (adds border)
        canvas_wrapper = ctk.CTkFrame(canvas_panel, fg_color=BORDER_COLOR,
                                       corner_radius=8)
        canvas_wrapper.pack(padx=15, pady=5)

        # Tkinter Canvas for drawing
        import tkinter as tk
        self.draw_canvas = tk.Canvas(
            canvas_wrapper,
            width=self.canvas_size,
            height=self.canvas_size,
            bg='white',
            cursor='crosshair',
            highlightthickness=2,
            highlightbackground=BORDER_COLOR
        )
        self.draw_canvas.pack(padx=3, pady=3)

        # Bind mouse events
        self.draw_canvas.bind('<Button-1>', self._start_drawing)
        self.draw_canvas.bind('<B1-Motion>', self._draw)
        self.draw_canvas.bind('<ButtonRelease-1>', self._stop_drawing)

        # Brush size slider
        brush_frame = ctk.CTkFrame(canvas_panel, fg_color='transparent')
        brush_frame.pack(padx=15, pady=(10, 5), fill='x')

        ctk.CTkLabel(brush_frame, text="Brush Size:",
                     font=ctk.CTkFont(size=11),
                     text_color=TEXT_SECONDARY).pack(side='left')

        self.brush_slider = ctk.CTkSlider(
            brush_frame, from_=8, to=30, number_of_steps=22,
            width=140, command=self._update_brush_size
        )
        self.brush_slider.set(self.brush_size)
        self.brush_slider.pack(side='left', padx=(8, 0))

        self.brush_label = ctk.CTkLabel(brush_frame, text=f"{self.brush_size}px",
                                        font=ctk.CTkFont(size=11),
                                        text_color=TEXT_SECONDARY)
        self.brush_label.pack(side='left', padx=(5, 0))

        # Buttons
        btn_frame = ctk.CTkFrame(canvas_panel, fg_color='transparent')
        btn_frame.pack(padx=15, pady=(10, 5), fill='x')

        self.predict_btn = ctk.CTkButton(
            btn_frame, text="🔍 Predict", command=self._predict,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=ACCENT_PRIMARY, hover_color="#c23152",
            height=38, corner_radius=8
        )
        self.predict_btn.pack(fill='x', pady=(0, 6))

        self.clear_btn = ctk.CTkButton(
            btn_frame, text="🗑️ Clear", command=self._clear_canvas,
            font=ctk.CTkFont(size=13),
            fg_color=BG_CARD, hover_color="#2a3040",
            border_width=1, border_color=BORDER_COLOR,
            height=34, corner_radius=8
        )
        self.clear_btn.pack(fill='x', pady=(0, 6))

        # Model controls
        model_frame = ctk.CTkFrame(canvas_panel, fg_color='transparent')
        model_frame.pack(padx=15, pady=(5, 5), fill='x')

        self.train_btn = ctk.CTkButton(
            model_frame, text="🧬 Train GA", command=self._start_training,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#0f3460", hover_color="#1a4a7a",
            height=34, corner_radius=8
        )
        self.train_btn.pack(fill='x', pady=(0, 6))

        self.stop_btn = ctk.CTkButton(
            model_frame, text="⏹ Stop Training", command=self._stop_training,
            font=ctk.CTkFont(size=12),
            fg_color="#8b0000", hover_color="#a52a2a",
            height=34, corner_radius=8, state='disabled'
        )
        self.stop_btn.pack(fill='x', pady=(0, 6))

        sub_btn_frame = ctk.CTkFrame(model_frame, fg_color='transparent')
        sub_btn_frame.pack(fill='x')
        sub_btn_frame.grid_columnconfigure(0, weight=1)
        sub_btn_frame.grid_columnconfigure(1, weight=1)

        self.save_btn = ctk.CTkButton(
            sub_btn_frame, text="💾 Save", command=self._save_model,
            font=ctk.CTkFont(size=11),
            fg_color=BG_CARD, hover_color="#2a3040",
            border_width=1, border_color=BORDER_COLOR,
            height=30, corner_radius=6
        )
        self.save_btn.grid(row=0, column=0, sticky='ew', padx=(0, 3))

        self.load_btn = ctk.CTkButton(
            sub_btn_frame, text="📂 Load", command=self._load_model,
            font=ctk.CTkFont(size=11),
            fg_color=BG_CARD, hover_color="#2a3040",
            border_width=1, border_color=BORDER_COLOR,
            height=30, corner_radius=6
        )
        self.load_btn.grid(row=0, column=1, sticky='ew', padx=(3, 0))

        # Compare button
        self.compare_btn = ctk.CTkButton(
            model_frame, text="📊 Compare vs Random",
            command=self._compare_with_random,
            font=ctk.CTkFont(size=11),
            fg_color=BG_CARD, hover_color="#2a3040",
            border_width=1, border_color=BORDER_COLOR,
            height=30, corner_radius=6
        )
        self.compare_btn.pack(fill='x', pady=(6, 10))

    def _build_prediction_panel(self):
        """Build the prediction results panel."""
        pred_panel = ctk.CTkFrame(self.content_frame, fg_color=BG_SURFACE,
                                   corner_radius=12, border_width=1,
                                   border_color=BORDER_COLOR, width=280)
        pred_panel.grid(row=0, column=1, sticky='ns', padx=(0, 10), pady=0)
        pred_panel.grid_propagate(False)

        # Title
        ctk.CTkLabel(
            pred_panel,
            text="🎯  Prediction",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(15, 5))

        # Big digit display
        self.digit_display = ctk.CTkLabel(
            pred_panel,
            text="—",
            font=ctk.CTkFont(family="Segoe UI", size=72, weight="bold"),
            text_color=ACCENT_PRIMARY
        )
        self.digit_display.pack(padx=15, pady=(5, 0))

        # Confidence
        self.confidence_label = ctk.CTkLabel(
            pred_panel,
            text="Confidence: —",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=ACCENT_GREEN
        )
        self.confidence_label.pack(padx=15, pady=(0, 10))

        # Separator
        sep = ctk.CTkFrame(pred_panel, fg_color=BORDER_COLOR, height=1)
        sep.pack(fill='x', padx=15, pady=5)

        # Per-class probabilities
        ctk.CTkLabel(
            pred_panel,
            text="Class Probabilities",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(5, 5))

        self.prob_labels = []
        probs_frame = ctk.CTkFrame(pred_panel, fg_color='transparent')
        probs_frame.pack(padx=15, pady=5, fill='x')

        for i in range(10):
            row_frame = ctk.CTkFrame(probs_frame, fg_color='transparent')
            row_frame.pack(fill='x', pady=1)

            digit_lbl = ctk.CTkLabel(
                row_frame, text=f"{i} :",
                font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
                text_color=TEXT_SECONDARY, width=30, anchor='e'
            )
            digit_lbl.pack(side='left')

            # Progress bar
            bar_bg = ctk.CTkFrame(row_frame, fg_color="#1a1a2e",
                                  height=14, corner_radius=4)
            bar_bg.pack(side='left', padx=(5, 5), fill='x', expand=True)
            bar_bg.pack_propagate(False)

            bar_fill = ctk.CTkFrame(bar_bg, fg_color=ACCENT_BLUE,
                                    corner_radius=4, width=0)
            bar_fill.place(x=0, y=0, relheight=1.0, relwidth=0.0)

            prob_lbl = ctk.CTkLabel(
                row_frame, text="0.00%",
                font=ctk.CTkFont(family="Consolas", size=11),
                text_color=TEXT_SECONDARY, width=60, anchor='e'
            )
            prob_lbl.pack(side='right')

            self.prob_labels.append((digit_lbl, bar_fill, prob_lbl))

        # Separator
        sep2 = ctk.CTkFrame(pred_panel, fg_color=BORDER_COLOR, height=1)
        sep2.pack(fill='x', padx=15, pady=(10, 5))

        # Probability histogram
        hist_frame = ctk.CTkFrame(pred_panel, fg_color='transparent')
        hist_frame.pack(fill='both', expand=True, padx=5, pady=(0, 10))

        self.prob_histogram = ProbabilityHistogram(hist_frame)

    def _build_dashboard_panel(self):
        """Build the training dashboard panel."""
        dash_panel = ctk.CTkFrame(self.content_frame, fg_color=BG_SURFACE,
                                   corner_radius=12, border_width=1,
                                   border_color=BORDER_COLOR)
        dash_panel.grid(row=0, column=2, sticky='nsew', pady=0)

        # Title
        ctk.CTkLabel(
            dash_panel,
            text="📊  Training Dashboard",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(15, 5))

        # Stats cards row
        stats_frame = ctk.CTkFrame(dash_panel, fg_color='transparent')
        stats_frame.pack(fill='x', padx=15, pady=5)

        # Create stat cards
        self.stat_cards = {}
        card_configs = [
            ('generation', 'Generation', '0 / 100', ACCENT_BLUE),
            ('best_fitness', 'Best Fitness', '—', ACCENT_PRIMARY),
            ('avg_fitness', 'Avg Fitness', '—', ACCENT_YELLOW),
            ('best_accuracy', 'Best Accuracy', '—', ACCENT_GREEN),
            ('mutation_rate', 'Mutation Rate', '—', ACCENT_BLUE),
            ('elapsed', 'Elapsed', '—', TEXT_SECONDARY),
            ('remaining', 'Remaining', '—', TEXT_SECONDARY),
            ('pop_size', 'Population', '—', ACCENT_BLUE),
        ]

        for i, (key, title, default, color) in enumerate(card_configs):
            card = self._create_stat_card(stats_frame, title, default, color)
            card.grid(row=i // 4, column=i % 4, padx=4, pady=4, sticky='ew')
            stats_frame.grid_columnconfigure(i % 4, weight=1)
            self.stat_cards[key] = card

        # Hyperparameter controls
        self._build_hyperparameter_controls(dash_panel)

        # Separator
        sep = ctk.CTkFrame(dash_panel, fg_color=BORDER_COLOR, height=1)
        sep.pack(fill='x', padx=15, pady=(5, 5))

        # Plot area
        plot_frame = ctk.CTkFrame(dash_panel, fg_color='transparent')
        plot_frame.pack(fill='both', expand=True, padx=10, pady=(0, 10))

        self.training_plots = TrainingPlots(plot_frame)

    def _create_stat_card(self, parent, title, value, color):
        """Create a small stat display card."""
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=8,
                           border_width=1, border_color=BORDER_COLOR)

        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=9),
                     text_color=TEXT_SECONDARY).pack(padx=8, pady=(6, 0))

        value_label = ctk.CTkLabel(card, text=value,
                                    font=ctk.CTkFont(size=13, weight="bold"),
                                    text_color=color)
        value_label.pack(padx=8, pady=(0, 6))

        card.value_label = value_label
        return card

    def _build_hyperparameter_controls(self, parent):
        """Build adjustable hyperparameter controls."""
        hyper_frame = ctk.CTkFrame(parent, fg_color='transparent')
        hyper_frame.pack(fill='x', padx=15, pady=5)

        ctk.CTkLabel(
            hyper_frame, text="⚙️  Hyperparameters",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_PRIMARY
        ).grid(row=0, column=0, columnspan=8, sticky='w', pady=(0, 5))

        # Row 1: Population, Generations, Batch Size
        self._hp_pop_size = self._create_hp_entry(
            hyper_frame, "Population:", "50", row=1, col=0)
        self._hp_generations = self._create_hp_entry(
            hyper_frame, "Generations:", "100", row=1, col=2)
        self._hp_batch_size = self._create_hp_entry(
            hyper_frame, "Batch Size:", "1000", row=1, col=4)

        # Row 2: Mutation, Crossover, Elitism
        self._hp_mutation = self._create_hp_entry(
            hyper_frame, "Mutation Rate:", "0.02", row=2, col=0)
        self._hp_crossover = self._create_hp_entry(
            hyper_frame, "Crossover Prob:", "0.8", row=2, col=2)
        self._hp_elitism = self._create_hp_entry(
            hyper_frame, "Elitism %:", "0.1", row=2, col=4)

        # Row 3: Selection & Crossover method
        ctk.CTkLabel(hyper_frame, text="Selection:",
                     font=ctk.CTkFont(size=10),
                     text_color=TEXT_SECONDARY).grid(row=3, column=0, sticky='e', padx=(0, 5))

        self._hp_selection = ctk.CTkComboBox(
            hyper_frame, values=["tournament", "roulette"],
            width=120, height=26, font=ctk.CTkFont(size=10),
            fg_color=BG_CARD, border_color=BORDER_COLOR
        )
        self._hp_selection.set("tournament")
        self._hp_selection.grid(row=3, column=1, padx=(0, 10), sticky='w')

        ctk.CTkLabel(hyper_frame, text="Crossover:",
                     font=ctk.CTkFont(size=10),
                     text_color=TEXT_SECONDARY).grid(row=3, column=2, sticky='e', padx=(0, 5))

        self._hp_crossover_method = ctk.CTkComboBox(
            hyper_frame, values=["uniform", "single_point", "arithmetic"],
            width=120, height=26, font=ctk.CTkFont(size=10),
            fg_color=BG_CARD, border_color=BORDER_COLOR
        )
        self._hp_crossover_method.set("uniform")
        self._hp_crossover_method.grid(row=3, column=3, padx=(0, 10), sticky='w')

        # Adaptive mutation checkbox
        self._hp_adaptive = ctk.CTkCheckBox(
            hyper_frame, text="Adaptive Mutation",
            font=ctk.CTkFont(size=10), text_color=TEXT_SECONDARY,
            fg_color=ACCENT_PRIMARY, hover_color="#c23152"
        )
        self._hp_adaptive.select()
        self._hp_adaptive.grid(row=3, column=4, columnspan=2, sticky='w', padx=(0, 10))

    def _create_hp_entry(self, parent, label, default, row, col):
        """Create a labeled hyperparameter entry."""
        ctk.CTkLabel(parent, text=label, font=ctk.CTkFont(size=10),
                     text_color=TEXT_SECONDARY).grid(
            row=row, column=col, sticky='e', padx=(0, 5), pady=2)

        entry = ctk.CTkEntry(parent, width=80, height=26,
                             font=ctk.CTkFont(size=10),
                             fg_color=BG_CARD, border_color=BORDER_COLOR)
        entry.insert(0, default)
        entry.grid(row=row, column=col + 1, sticky='w', padx=(0, 10), pady=2)
        return entry

    # ══════════════════════════════════════════
    # DRAWING FUNCTIONALITY
    # ══════════════════════════════════════════

    def _start_drawing(self, event):
        self.drawing = True
        self.last_x = event.x
        self.last_y = event.y

    def _draw(self, event):
        if self.drawing:
            x, y = event.x, event.y
            r = self.brush_size // 2

            # Draw on tkinter canvas
            self.draw_canvas.create_oval(
                x - r, y - r, x + r, y + r,
                fill='black', outline='black'
            )

            # Draw line for smooth strokes
            if self.last_x is not None:
                self.draw_canvas.create_line(
                    self.last_x, self.last_y, x, y,
                    width=self.brush_size, fill='black',
                    capstyle='round', joinstyle='round'
                )
                # Also draw on PIL image
                self.pil_draw.line(
                    [self.last_x, self.last_y, x, y],
                    fill='black', width=self.brush_size
                )

            # Draw circle on PIL image
            self.pil_draw.ellipse(
                [x - r, y - r, x + r, y + r],
                fill='black'
            )

            self.last_x = x
            self.last_y = y

    def _stop_drawing(self, event):
        self.drawing = False
        self.last_x = None
        self.last_y = None

    def _update_brush_size(self, value):
        self.brush_size = int(value)
        self.brush_label.configure(text=f"{self.brush_size}px")

    def _clear_canvas(self):
        """Clear the drawing canvas."""
        self.draw_canvas.delete('all')
        self.pil_image = Image.new('RGB', (self.canvas_size, self.canvas_size), 'white')
        self.pil_draw = ImageDraw.Draw(self.pil_image)

        # Reset prediction display
        self.digit_display.configure(text="—", text_color=ACCENT_PRIMARY)
        self.confidence_label.configure(text="Confidence: —")
        for _, bar_fill, prob_lbl in self.prob_labels:
            bar_fill.place_configure(relwidth=0.0)
            prob_lbl.configure(text="0.00%")

    # ══════════════════════════════════════════
    # PREDICTION
    # ══════════════════════════════════════════

    def _predict(self):
        """Process the canvas drawing and make a prediction."""
        if self.neural_network is None:
            self._show_message("No Model Loaded",
                             "Please train a model or load a saved one first.")
            return

        # Preprocess the canvas image
        input_vector = preprocess_canvas_image(self.pil_image)

        # Check if the canvas is blank
        if np.max(input_vector) < 0.01:
            self._show_message("Empty Canvas",
                             "Please draw a digit first!")
            return

        # Make prediction
        predicted_class, confidence, probabilities = self.neural_network.predict(input_vector)

        # Update digit display
        self.digit_display.configure(
            text=str(predicted_class),
            text_color=ACCENT_PRIMARY
        )

        # Update confidence
        conf_color = ACCENT_GREEN if confidence > 0.7 else ACCENT_YELLOW if confidence > 0.4 else ACCENT_PRIMARY
        self.confidence_label.configure(
            text=f"Confidence: {confidence * 100:.1f}%",
            text_color=conf_color
        )

        # Update per-class probabilities
        for i, (digit_lbl, bar_fill, prob_lbl) in enumerate(self.prob_labels):
            prob = probabilities[i]
            prob_lbl.configure(text=f"{prob * 100:.2f}%")

            # Update bar width
            bar_fill.place_configure(relwidth=max(0.01, prob))

            # Highlight predicted class
            if i == predicted_class:
                digit_lbl.configure(text_color=ACCENT_PRIMARY)
                prob_lbl.configure(text_color=ACCENT_PRIMARY)
                bar_fill.configure(fg_color=ACCENT_PRIMARY)
            else:
                digit_lbl.configure(text_color=TEXT_SECONDARY)
                prob_lbl.configure(text_color=TEXT_SECONDARY)
                bar_fill.configure(fg_color=ACCENT_BLUE)

        # Update histogram
        self.prob_histogram.update(probabilities, predicted_class)

    # ══════════════════════════════════════════
    # TRAINING
    # ══════════════════════════════════════════

    def _get_hyperparameters(self) -> dict:
        """Read hyperparameters from the GUI controls."""
        try:
            return {
                'population_size': int(self._hp_pop_size.get()),
                'num_generations': int(self._hp_generations.get()),
                'batch_size': int(self._hp_batch_size.get()),
                'mutation_rate': float(self._hp_mutation.get()),
                'crossover_rate': float(self._hp_crossover.get()),
                'elite_fraction': float(self._hp_elitism.get()),
                'selection_method': self._hp_selection.get(),
                'crossover_method': self._hp_crossover_method.get(),
                'adaptive_mutation': self._hp_adaptive.get(),
            }
        except ValueError as e:
            self._show_message("Invalid Parameters",
                             f"Please check hyperparameter values:\n{e}")
            return None

    def _load_dataset(self):
        """Load MNIST dataset if not already loaded."""
        if self.dataset_loaded:
            return True

        self.status_label.configure(text="● Loading MNIST...", text_color=ACCENT_YELLOW)
        self.update_idletasks()

        try:
            from dataset import load_mnist
            (self.X_train, _, self.y_train_onehot,
             self.X_test, self.y_test, self.y_test_onehot) = load_mnist()
            self.dataset_loaded = True
            self.status_label.configure(text="● Dataset Ready", text_color=ACCENT_GREEN)
            return True
        except Exception as e:
            self._show_message("Dataset Error", f"Failed to load MNIST:\n{e}")
            self.status_label.configure(text="● Error", text_color=ACCENT_PRIMARY)
            return False

    def _start_training(self):
        """Start GA training in a background thread."""
        if self.is_training:
            self._show_message("Training Active",
                             "Training is already in progress.")
            return

        params = self._get_hyperparameters()
        if params is None:
            return

        # Load dataset
        if not self._load_dataset():
            return

        self.is_training = True
        self.train_btn.configure(state='disabled')
        self.stop_btn.configure(state='normal')
        self.status_label.configure(text="● Training...", text_color=ACCENT_YELLOW)

        # Update population size display
        self.stat_cards['pop_size'].value_label.configure(
            text=str(params['population_size']))

        # Create GA instance
        self.ga = GeneticAlgorithm(
            architecture=[784, 128, 64, 10],
            population_size=params['population_size'],
            elite_fraction=params['elite_fraction'],
            mutation_rate=params['mutation_rate'],
            crossover_rate=params['crossover_rate'],
            selection_method=params['selection_method'],
            crossover_method=params['crossover_method'],
            adaptive_mutation=bool(params['adaptive_mutation']),
            batch_size=params['batch_size'],
            n_workers=0  # Sequential for thread safety with GUI
        )

        num_gens = params['num_generations']

        def training_thread():
            try:
                self.ga.initialize_population()

                def on_generation(stats, ga):
                    # Schedule GUI update on main thread
                    self.after(0, self._update_dashboard, stats, num_gens)

                best = self.ga.train(
                    self.X_train, self.y_train_onehot,
                    num_generations=num_gens,
                    callback=on_generation
                )

                # Set the best network
                weights, biases = best.decode()
                self.neural_network = NeuralNetwork([784, 128, 64, 10], weights, biases)

                # Evaluate on test set
                test_acc, test_loss = self.neural_network.evaluate(
                    self.X_test, self.y_test_onehot)

                self.after(0, self._training_complete, test_acc, test_loss)

            except Exception as e:
                self.after(0, self._training_error, str(e))

        self.training_thread = threading.Thread(target=training_thread, daemon=True)
        self.training_thread.start()

    def _update_dashboard(self, stats, total_gens):
        """Update the training dashboard with new generation stats."""
        gen = stats['generation']

        self.stat_cards['generation'].value_label.configure(
            text=f"{gen} / {total_gens}")
        self.stat_cards['best_fitness'].value_label.configure(
            text=f"{stats['best_fitness']:.4f}")
        self.stat_cards['avg_fitness'].value_label.configure(
            text=f"{stats['avg_fitness']:.4f}")
        self.stat_cards['best_accuracy'].value_label.configure(
            text=f"{stats['best_accuracy']*100:.1f}%")
        self.stat_cards['mutation_rate'].value_label.configure(
            text=f"{stats['mutation_rate']:.4f}")

        elapsed = stats.get('elapsed', 0)
        self.stat_cards['elapsed'].value_label.configure(
            text=format_time(elapsed))

        remaining = estimate_remaining_time(elapsed, gen, total_gens)
        self.stat_cards['remaining'].value_label.configure(text=remaining)

        # Update plots
        if self.ga and self.ga.population:
            pop = self.ga.population
            self.training_plots.update(
                pop.best_fitness_history,
                pop.avg_fitness_history,
                pop.best_accuracy_history,
                pop.best_loss_history
            )

    def _training_complete(self, test_acc, test_loss):
        """Handle training completion."""
        self.is_training = False
        self.train_btn.configure(state='normal')
        self.stop_btn.configure(state='disabled')
        self.status_label.configure(
            text=f"● Trained (Test: {test_acc*100:.1f}%)",
            text_color=ACCENT_GREEN
        )
        self._show_message("Training Complete",
                         f"Test Accuracy: {test_acc*100:.2f}%\n"
                         f"Test Loss: {test_loss:.4f}\n\n"
                         f"You can now draw digits and predict!\n"
                         f"Remember to save the model.")

    def _training_error(self, error_msg):
        """Handle training error."""
        self.is_training = False
        self.train_btn.configure(state='normal')
        self.stop_btn.configure(state='disabled')
        self.status_label.configure(text="● Error", text_color=ACCENT_PRIMARY)
        self._show_message("Training Error", f"An error occurred:\n{error_msg}")

    def _stop_training(self):
        """Stop the current training run."""
        if self.ga:
            self.ga.stop_training()
        self.stop_btn.configure(state='disabled')

    # ══════════════════════════════════════════
    # MODEL SAVE / LOAD
    # ══════════════════════════════════════════

    def _save_model(self):
        """Save the current model to disk."""
        if self.neural_network is None:
            self._show_message("No Model", "No model to save. Train a model first.")
            return

        filepath = get_default_model_path()

        metadata = {}
        if self.ga and self.ga.population:
            best = self.ga.population.best_individual
            metadata = {
                'fitness': best.fitness,
                'accuracy': best.accuracy,
                'loss': best.loss,
                'generation': self.ga.population.generation,
            }

        save_model(filepath,
                  self.neural_network.weights,
                  self.neural_network.biases,
                  self.neural_network.architecture,
                  metadata)

        self._show_message("Model Saved", f"Model saved to:\n{filepath}")

    def _load_model(self):
        """Load a model from disk."""
        filepath = get_default_model_path()

        if not model_exists(filepath):
            self._show_message("No Model Found",
                             f"No saved model found at:\n{filepath}\n\n"
                             "Please train a model first.")
            return

        try:
            weights, biases, architecture, metadata = load_model(filepath)
            self.neural_network = NeuralNetwork(architecture, weights, biases)

            acc_str = ""
            if 'accuracy' in metadata:
                acc_str = f"\nAccuracy: {metadata['accuracy']*100:.1f}%"

            self.status_label.configure(
                text=f"● Model Loaded{acc_str}",
                text_color=ACCENT_GREEN
            )
            self._show_message("Model Loaded",
                             f"Model loaded successfully!\n"
                             f"Architecture: {' -> '.join(map(str, architecture))}"
                             f"{acc_str}")
        except Exception as e:
            self._show_message("Load Error", f"Failed to load model:\n{e}")

    def _try_autoload_model(self):
        """Try to auto-load saved model on startup."""
        filepath = get_default_model_path()
        if model_exists(filepath):
            try:
                weights, biases, architecture, metadata = load_model(filepath)
                self.neural_network = NeuralNetwork(architecture, weights, biases)

                acc_str = ""
                if 'accuracy' in metadata:
                    acc_str = f" ({metadata['accuracy']*100:.1f}%)"

                self.status_label.configure(
                    text=f"● Model Loaded{acc_str}",
                    text_color=ACCENT_GREEN
                )
            except Exception:
                self.status_label.configure(
                    text="● No Model — Train or Load",
                    text_color=ACCENT_YELLOW
                )
        else:
            self.status_label.configure(
                text="● No Model — Train or Load",
                text_color=ACCENT_YELLOW
            )

    # ══════════════════════════════════════════
    # MODEL COMPARISON
    # ══════════════════════════════════════════

    def _compare_with_random(self):
        """Compare the evolved network against a randomly initialized one."""
        if self.neural_network is None:
            self._show_message("No Model",
                             "Train or load a model first to compare.")
            return

        if not self._load_dataset():
            return

        self.status_label.configure(text="● Comparing...", text_color=ACCENT_YELLOW)
        self.update_idletasks()

        # Evaluate evolved network on test set
        evolved_acc, evolved_loss = self.neural_network.evaluate(
            self.X_test, self.y_test_onehot)

        # Create a random network with the same architecture
        random_nn = NeuralNetwork(self.neural_network.architecture)
        random_acc, random_loss = random_nn.evaluate(
            self.X_test, self.y_test_onehot)

        self.status_label.configure(text="● Ready", text_color=ACCENT_GREEN)

        self._show_message(
            "Model Comparison",
            f"  Evolved GA Network:\n"
            f"    Accuracy: {evolved_acc*100:.2f}%\n"
            f"    Loss:     {evolved_loss:.4f}\n\n"
            f"  Random Network:\n"
            f"    Accuracy: {random_acc*100:.2f}%\n"
            f"    Loss:     {random_loss:.4f}\n\n"
            f"  Improvement: +{(evolved_acc - random_acc)*100:.2f}% accuracy"
        )

    # ══════════════════════════════════════════
    # UTILITIES
    # ══════════════════════════════════════════

    def _show_message(self, title, message):
        """Show a popup message dialog."""
        dialog = ctk.CTkToplevel(self)
        dialog.title(title)
        dialog.geometry("420x250")
        dialog.transient(self)
        dialog.grab_set()

        # Center the dialog
        dialog.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() - 420) // 2
        y = self.winfo_y() + (self.winfo_height() - 250) // 2
        dialog.geometry(f"+{x}+{y}")

        frame = ctk.CTkFrame(dialog, fg_color=BG_SURFACE, corner_radius=0)
        frame.pack(fill='both', expand=True)

        ctk.CTkLabel(frame, text=title,
                     font=ctk.CTkFont(size=16, weight="bold"),
                     text_color=TEXT_PRIMARY).pack(padx=20, pady=(20, 10))

        ctk.CTkLabel(frame, text=message,
                     font=ctk.CTkFont(size=12),
                     text_color=TEXT_SECONDARY,
                     justify='left', wraplength=380).pack(padx=20, pady=5)

        ctk.CTkButton(frame, text="OK", command=dialog.destroy,
                      fg_color=ACCENT_PRIMARY, hover_color="#c23152",
                      height=32, width=100, corner_radius=6).pack(pady=(15, 20))
