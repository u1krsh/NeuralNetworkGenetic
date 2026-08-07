"""
gui.py — Modern Dark-Mode GUI with CustomTkinter
===================================================

The main application interface featuring a premium tabbed layout:
    - Tab 1: ✏️ Draw & Predict — Drawing canvas + prediction results + 28×28 preview
    - Tab 2: 🧬 Train Model — Hyperparameters + presets + live training dashboard
    - Tab 3: 🔐 Handwriting Verify — Enrollment + verification + profile management
    - Tab 4: 📊 Analysis — Confusion matrix, model comparison, export

Built with CustomTkinter for a modern, dark-themed appearance.
"""

import os
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image, ImageDraw, ImageTk

import customtkinter as ctk

from neural_network import NeuralNetwork
from genetic_algorithm import GeneticAlgorithm
from chromosome import Chromosome
from preprocess import (preprocess_canvas_image, preprocess_external_image,
                        generate_tta_augmentations, generate_tta_augmentations_from_vector)
from visualization import TrainingPlots, ProbabilityHistogram, create_confusion_matrix
from utils import (save_model, load_model, model_exists,
                   format_time, estimate_remaining_time,
                   format_percentage, get_default_model_path,
                   count_parameters)
from handwriting_verifier import HandwritingVerifier
from feature_extractor import combined_similarity


# ──────────────────────────────────────────
# Color Constants — Premium Dark Theme
# ──────────────────────────────────────────
BG_DARK = "#0a0e17"
BG_SURFACE = "#111827"
BG_CARD = "#1a2332"
BG_CARD_HOVER = "#243044"
ACCENT_PRIMARY = "#e94560"
ACCENT_GREEN = "#34d399"
ACCENT_YELLOW = "#fbbf24"
ACCENT_BLUE = "#60a5fa"
ACCENT_PURPLE = "#a78bfa"
ACCENT_CYAN = "#22d3ee"
TEXT_PRIMARY = "#f1f5f9"
TEXT_SECONDARY = "#94a3b8"
TEXT_MUTED = "#64748b"
BORDER_COLOR = "#1e293b"
BORDER_GLOW = "#334155"
GRADIENT_START = "#0f172a"
GRADIENT_END = "#1e1b4b"

# ──────────────────────────────────────────
# Training Presets
# ──────────────────────────────────────────
TRAINING_PRESETS = {
    "⚡ Quick Test (~5 min)": {
        'population_size': 30, 'num_generations': 25, 'batch_size': 500,
        'mutation_rate': 0.03, 'crossover_rate': 0.8, 'elite_fraction': 0.1,
        'selection_method': 'tournament', 'crossover_method': 'uniform',
        'adaptive_mutation': True,
        'description': "Fast test run. ~40-55% accuracy. Good for verifying setup.",
    },
    "⭐ Balanced (Recommended, ~20 min)": {
        'population_size': 80, 'num_generations': 150, 'batch_size': 2000,
        'mutation_rate': 0.02, 'crossover_rate': 0.85, 'elite_fraction': 0.1,
        'selection_method': 'tournament', 'crossover_method': 'uniform',
        'adaptive_mutation': True,
        'description': "Best balance of time vs accuracy. ~65-75%.",
    },
    "🏆 High Quality (~1 hr)": {
        'population_size': 150, 'num_generations': 300, 'batch_size': 3000,
        'mutation_rate': 0.015, 'crossover_rate': 0.9, 'elite_fraction': 0.08,
        'selection_method': 'tournament', 'crossover_method': 'uniform',
        'adaptive_mutation': True,
        'description': "Longer training for better results. ~75-85%.",
    },
    "🔥 Maximum Effort (~2+ hrs)": {
        'population_size': 200, 'num_generations': 500, 'batch_size': 5000,
        'mutation_rate': 0.01, 'crossover_rate': 0.9, 'elite_fraction': 0.05,
        'selection_method': 'tournament', 'crossover_method': 'arithmetic',
        'adaptive_mutation': True,
        'description': "Maximum quality. ~80-90%. Very slow.",
    },
    "🔧 Custom": {
        'description': "Set your own hyperparameters below.",
    },
}


class DigitRecognizerApp(ctk.CTk):
    """
    Main application window for the GA-evolved digit recognizer.
    """

    def __init__(self):
        super().__init__()

        # ── Window Configuration ──
        self.title("🧬 Neural Network Digit Recognizer — Genetic Algorithm")
        self.geometry("1500x900")
        self.minsize(1300, 800)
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

        # Accuracy mode (TTA)
        self.accuracy_mode = True  # Default to accurate mode

        # PIL image for canvas capture
        self.pil_image = Image.new('RGB', (self.canvas_size, self.canvas_size), 'white')
        self.pil_draw = ImageDraw.Draw(self.pil_image)

        # Handwriting verifier
        self.verifier = HandwritingVerifier()

        # Toast queue
        self._toast_widgets = []

        self._build_ui()
        self._bind_keyboard_shortcuts()
        self._try_autoload_model()

        # Handle clean window close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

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

        # Tabbed content
        self.tabview = ctk.CTkTabview(
            self.main_frame,
            fg_color=BG_SURFACE,
            segmented_button_fg_color=BG_CARD,
            segmented_button_selected_color=ACCENT_PRIMARY,
            segmented_button_selected_hover_color="#c23152",
            segmented_button_unselected_color=BG_CARD,
            segmented_button_unselected_hover_color=BG_CARD_HOVER,
            text_color=TEXT_PRIMARY,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        self.tabview.pack(fill='both', expand=True, padx=15, pady=(0, 15))

        # Create tabs
        self.tab_predict = self.tabview.add("  ✏️ Draw & Predict  ")
        self.tab_train = self.tabview.add("  🧬 Train Model  ")
        self.tab_verify = self.tabview.add("  🔐 Handwriting Verify  ")
        self.tab_analysis = self.tabview.add("  📊 Analysis  ")

        # Build each tab
        self._build_predict_tab()
        self._build_train_tab()
        self._build_verify_tab()
        self._build_analysis_tab()

        # Default tab
        self.tabview.set("  ✏️ Draw & Predict  ")

    def _build_title_bar(self):
        """Build the app title bar with gradient effect."""
        title_frame = ctk.CTkFrame(self.main_frame, fg_color=BG_SURFACE, height=60,
                                   corner_radius=0, border_width=0)
        title_frame.pack(fill='x', padx=0, pady=0)
        title_frame.pack_propagate(False)

        # Left side — title
        title_left = ctk.CTkFrame(title_frame, fg_color='transparent')
        title_left.pack(side='left', padx=20, pady=10)

        ctk.CTkLabel(
            title_left,
            text="🧬  Neural Network Digit Recognizer",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(side='left')

        ctk.CTkLabel(
            title_left,
            text="  — Genetic Algorithm",
            font=ctk.CTkFont(family="Segoe UI", size=14),
            text_color=TEXT_MUTED
        ).pack(side='left', padx=(0, 10))

        # Right side — status + model info
        title_right = ctk.CTkFrame(title_frame, fg_color='transparent')
        title_right.pack(side='right', padx=20, pady=10)

        self.model_info_label = ctk.CTkLabel(
            title_right,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED
        )
        self.model_info_label.pack(side='right', padx=(10, 0))

        self.status_label = ctk.CTkLabel(
            title_right,
            text="● Ready",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=ACCENT_GREEN
        )
        self.status_label.pack(side='right')

    # ═══════════════════════════════════════════
    # TAB 1: DRAW & PREDICT
    # ═══════════════════════════════════════════

    def _build_predict_tab(self):
        """Build the Draw & Predict tab."""
        tab = self.tab_predict
        tab.grid_columnconfigure(0, weight=0)
        tab.grid_columnconfigure(1, weight=0)
        tab.grid_columnconfigure(2, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        # Left: Drawing Canvas
        self._build_canvas_panel(tab)

        # Middle: Prediction Results
        self._build_prediction_panel(tab)

        # Right: Probability chart
        self._build_prob_chart_panel(tab)

    def _build_canvas_panel(self, parent):
        """Build the drawing canvas section."""
        canvas_panel = ctk.CTkFrame(parent, fg_color=BG_CARD,
                                    corner_radius=12, border_width=1,
                                    border_color=BORDER_COLOR)
        canvas_panel.grid(row=0, column=0, sticky='ns', padx=(10, 8), pady=10)

        # Section title
        header = ctk.CTkFrame(canvas_panel, fg_color='transparent')
        header.pack(padx=15, pady=(15, 5), fill='x')

        ctk.CTkLabel(
            header,
            text="✏️  Draw a Digit",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(side='left')

        ctk.CTkLabel(
            canvas_panel,
            text="Draw a single digit (0–9) on the canvas below",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_SECONDARY
        ).pack(padx=15, pady=(0, 8))

        # Canvas wrapper
        canvas_wrapper = ctk.CTkFrame(canvas_panel, fg_color=BORDER_COLOR,
                                       corner_radius=10)
        canvas_wrapper.pack(padx=15, pady=5)

        self.draw_canvas = tk.Canvas(
            canvas_wrapper,
            width=self.canvas_size,
            height=self.canvas_size,
            bg='white',
            cursor='crosshair',
            highlightthickness=2,
            highlightbackground=BORDER_GLOW
        )
        self.draw_canvas.pack(padx=4, pady=4)

        # Bind mouse events
        self.draw_canvas.bind('<Button-1>', self._start_drawing)
        self.draw_canvas.bind('<B1-Motion>', self._draw)
        self.draw_canvas.bind('<ButtonRelease-1>', self._stop_drawing)

        # 28×28 Preview
        preview_frame = ctk.CTkFrame(canvas_panel, fg_color='transparent')
        preview_frame.pack(padx=15, pady=(8, 5), fill='x')

        ctk.CTkLabel(preview_frame, text="Neural Network sees:",
                     font=ctk.CTkFont(size=10),
                     text_color=TEXT_MUTED).pack(side='left')

        self.preview_label = ctk.CTkLabel(preview_frame, text="",
                                          width=56, height=56)
        self.preview_label.pack(side='left', padx=(10, 0))

        # Brush size slider
        brush_frame = ctk.CTkFrame(canvas_panel, fg_color='transparent')
        brush_frame.pack(padx=15, pady=(5, 5), fill='x')

        ctk.CTkLabel(brush_frame, text="Brush:",
                     font=ctk.CTkFont(size=11),
                     text_color=TEXT_SECONDARY).pack(side='left')

        self.brush_slider = ctk.CTkSlider(
            brush_frame, from_=8, to=30, number_of_steps=22,
            width=130, command=self._update_brush_size,
            progress_color=ACCENT_PRIMARY, button_color=ACCENT_PRIMARY,
            button_hover_color="#c23152"
        )
        self.brush_slider.set(self.brush_size)
        self.brush_slider.pack(side='left', padx=(8, 0))

        self.brush_label = ctk.CTkLabel(brush_frame, text=f"{self.brush_size}px",
                                        font=ctk.CTkFont(size=11),
                                        text_color=TEXT_SECONDARY)
        self.brush_label.pack(side='left', padx=(5, 0))

        # Accuracy Mode toggle
        mode_frame = ctk.CTkFrame(canvas_panel, fg_color=BG_SURFACE,
                                   corner_radius=8, border_width=1,
                                   border_color=BORDER_COLOR)
        mode_frame.pack(padx=15, pady=(8, 5), fill='x')

        mode_inner = ctk.CTkFrame(mode_frame, fg_color='transparent')
        mode_inner.pack(padx=10, pady=6, fill='x')

        ctk.CTkLabel(
            mode_inner, text="🎯 Accuracy Mode:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(side='left')

        self._accuracy_mode_var = ctk.StringVar(value="🔬 Accurate")
        self._accuracy_toggle = ctk.CTkSegmentedButton(
            mode_inner,
            values=["⚡ Fast", "🔬 Accurate"],
            variable=self._accuracy_mode_var,
            command=self._on_accuracy_mode_change,
            font=ctk.CTkFont(size=10, weight="bold"),
            selected_color=ACCENT_GREEN,
            selected_hover_color="#059669",
            unselected_color=BG_CARD,
            unselected_hover_color=BG_CARD_HOVER,
            height=26,
            corner_radius=6,
        )
        self._accuracy_toggle.pack(side='right')

        self._accuracy_hint = ctk.CTkLabel(
            mode_frame,
            text="TTA ensemble (24 augmentations) — slower but much more accurate",
            font=ctk.CTkFont(size=9),
            text_color=TEXT_MUTED
        )
        self._accuracy_hint.pack(padx=10, pady=(0, 5))

        # Action buttons
        btn_frame = ctk.CTkFrame(canvas_panel, fg_color='transparent')
        btn_frame.pack(padx=15, pady=(5, 5), fill='x')

        self.predict_btn = ctk.CTkButton(
            btn_frame, text="🔍  Predict", command=self._predict,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT_PRIMARY, hover_color="#c23152",
            height=42, corner_radius=10
        )
        self.predict_btn.pack(fill='x', pady=(0, 6))

        self.clear_btn = ctk.CTkButton(
            btn_frame, text="🗑️  Clear Canvas", command=self._clear_canvas,
            font=ctk.CTkFont(size=12),
            fg_color=BG_SURFACE, hover_color=BG_CARD_HOVER,
            border_width=1, border_color=BORDER_COLOR,
            height=36, corner_radius=8
        )
        self.clear_btn.pack(fill='x', pady=(0, 6))

        # Model buttons row
        model_frame = ctk.CTkFrame(canvas_panel, fg_color='transparent')
        model_frame.pack(padx=15, pady=(5, 15), fill='x')
        model_frame.grid_columnconfigure(0, weight=1)
        model_frame.grid_columnconfigure(1, weight=1)

        self.save_btn = ctk.CTkButton(
            model_frame, text="💾 Save", command=self._save_model,
            font=ctk.CTkFont(size=11),
            fg_color=BG_SURFACE, hover_color=BG_CARD_HOVER,
            border_width=1, border_color=BORDER_COLOR,
            height=32, corner_radius=6
        )
        self.save_btn.grid(row=0, column=0, sticky='ew', padx=(0, 3))

        self.load_btn = ctk.CTkButton(
            model_frame, text="📂 Load", command=self._load_model,
            font=ctk.CTkFont(size=11),
            fg_color=BG_SURFACE, hover_color=BG_CARD_HOVER,
            border_width=1, border_color=BORDER_COLOR,
            height=32, corner_radius=6
        )
        self.load_btn.grid(row=0, column=1, sticky='ew', padx=(3, 0))

        # Load image button
        self.load_img_btn = ctk.CTkButton(
            model_frame, text="🖼️ Load Image", command=self._load_external_image,
            font=ctk.CTkFont(size=11),
            fg_color=BG_SURFACE, hover_color=BG_CARD_HOVER,
            border_width=1, border_color=BORDER_COLOR,
            height=32, corner_radius=6
        )
        self.load_img_btn.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(6, 0))

    def _build_prediction_panel(self, parent):
        """Build the prediction results panel."""
        pred_panel = ctk.CTkFrame(parent, fg_color=BG_CARD,
                                   corner_radius=12, border_width=1,
                                   border_color=BORDER_COLOR, width=300)
        pred_panel.grid(row=0, column=1, sticky='ns', padx=(0, 8), pady=10)
        pred_panel.grid_propagate(False)

        # Title
        ctk.CTkLabel(
            pred_panel,
            text="🎯  Prediction",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(15, 5))

        # Big digit display
        digit_frame = ctk.CTkFrame(pred_panel, fg_color=BG_SURFACE,
                                    corner_radius=16, border_width=2,
                                    border_color=BORDER_COLOR)
        digit_frame.pack(padx=20, pady=(5, 5))

        self.digit_display = ctk.CTkLabel(
            digit_frame,
            text="—",
            font=ctk.CTkFont(family="Segoe UI", size=80, weight="bold"),
            text_color=ACCENT_PRIMARY
        )
        self.digit_display.pack(padx=30, pady=(10, 5))

        # Confidence
        self.confidence_label = ctk.CTkLabel(
            digit_frame,
            text="Confidence: —",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=ACCENT_GREEN
        )
        self.confidence_label.pack(padx=15, pady=(0, 10))

        # Separator
        ctk.CTkFrame(pred_panel, fg_color=BORDER_COLOR, height=1).pack(
            fill='x', padx=15, pady=8)

        # Per-class probabilities
        ctk.CTkLabel(
            pred_panel,
            text="Class Probabilities",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(3, 5))

        self.prob_labels = []
        probs_frame = ctk.CTkFrame(pred_panel, fg_color='transparent')
        probs_frame.pack(padx=12, pady=3, fill='x')

        for i in range(10):
            row_frame = ctk.CTkFrame(probs_frame, fg_color='transparent')
            row_frame.pack(fill='x', pady=1)

            digit_lbl = ctk.CTkLabel(
                row_frame, text="-",
                font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
                text_color=TEXT_SECONDARY, width=20, anchor='e'
            )
            digit_lbl.pack(side='left')

            # Progress bar background
            bar_bg = ctk.CTkFrame(row_frame, fg_color="#0f172a",
                                  height=14, corner_radius=4)
            bar_bg.pack(side='left', padx=(5, 5), fill='x', expand=True)
            bar_bg.pack_propagate(False)

            bar_fill = ctk.CTkFrame(bar_bg, fg_color=ACCENT_BLUE,
                                    corner_radius=4, width=0)
            bar_fill.place(x=0, y=0, relheight=1.0, relwidth=0.0)

            prob_lbl = ctk.CTkLabel(
                row_frame, text="0.0%",
                font=ctk.CTkFont(family="Consolas", size=10),
                text_color=TEXT_SECONDARY, width=50, anchor='e'
            )
            prob_lbl.pack(side='right')

            self.prob_labels.append((digit_lbl, bar_fill, prob_lbl))

        # Keyboard hints
        hints_frame = ctk.CTkFrame(pred_panel, fg_color='transparent')
        hints_frame.pack(fill='x', padx=15, pady=(10, 10), side='bottom')

        ctk.CTkLabel(hints_frame, text="⌨ Enter=Predict  Del=Clear  Ctrl+S=Save",
                     font=ctk.CTkFont(size=9), text_color=TEXT_MUTED).pack()

    def _build_prob_chart_panel(self, parent):
        """Build the probability chart panel."""
        chart_panel = ctk.CTkFrame(parent, fg_color=BG_CARD,
                                    corner_radius=12, border_width=1,
                                    border_color=BORDER_COLOR)
        chart_panel.grid(row=0, column=2, sticky='nsew', padx=(0, 10), pady=10)

        ctk.CTkLabel(
            chart_panel,
            text="📊  Probability Distribution",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(15, 5))

        # Probability histogram
        hist_frame = ctk.CTkFrame(chart_panel, fg_color='transparent')
        hist_frame.pack(fill='both', expand=True, padx=10, pady=(0, 10))

        self.prob_histogram = ProbabilityHistogram(hist_frame)

    # ═══════════════════════════════════════════
    # TAB 2: TRAIN MODEL
    # ═══════════════════════════════════════════

    def _build_train_tab(self):
        """Build the training tab."""
        tab = self.tab_train

        # Top row: Preset + Hyperparameters
        top_frame = ctk.CTkFrame(tab, fg_color='transparent')
        top_frame.pack(fill='x', padx=10, pady=(10, 5))

        # Preset selector
        preset_frame = ctk.CTkFrame(top_frame, fg_color=BG_CARD,
                                     corner_radius=10, border_width=1,
                                     border_color=BORDER_COLOR)
        preset_frame.pack(fill='x', pady=(0, 8))

        preset_header = ctk.CTkFrame(preset_frame, fg_color='transparent')
        preset_header.pack(fill='x', padx=15, pady=(12, 5))

        ctk.CTkLabel(
            preset_header,
            text="⚡  Training Preset",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(side='left')

        self._preset_combo = ctk.CTkComboBox(
            preset_header,
            values=list(TRAINING_PRESETS.keys()),
            width=320, height=32,
            font=ctk.CTkFont(size=12),
            fg_color=BG_SURFACE, border_color=BORDER_COLOR,
            button_color=ACCENT_PRIMARY, button_hover_color="#c23152",
            dropdown_fg_color=BG_CARD, dropdown_hover_color=BG_CARD_HOVER,
            command=self._on_preset_change,
        )
        self._preset_combo.set("⭐ Balanced (Recommended, ~20 min)")
        self._preset_combo.pack(side='left', padx=(15, 0))

        self._preset_desc = ctk.CTkLabel(
            preset_frame,
            text="Best balance of time vs accuracy. ~65-75%.",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MUTED
        )
        self._preset_desc.pack(padx=15, pady=(0, 12))

        # Hyperparameter controls
        self._build_hyperparameter_controls(top_frame)

        # Training controls row
        ctrl_frame = ctk.CTkFrame(top_frame, fg_color='transparent')
        ctrl_frame.pack(fill='x', pady=(5, 0))

        self.train_btn = ctk.CTkButton(
            ctrl_frame, text="🧬  Start Training", command=self._start_training,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT_PRIMARY, hover_color="#c23152",
            height=42, corner_radius=10, width=220
        )
        self.train_btn.pack(side='left', padx=(0, 8))

        self.stop_btn = ctk.CTkButton(
            ctrl_frame, text="⏹  Stop", command=self._stop_training,
            font=ctk.CTkFont(size=13),
            fg_color="#7f1d1d", hover_color="#991b1b",
            height=42, corner_radius=10, width=120,
            state='disabled'
        )
        self.stop_btn.pack(side='left', padx=(0, 15))

        # Progress bar
        self.train_progress = ctk.CTkProgressBar(
            ctrl_frame, width=300, height=14,
            progress_color=ACCENT_PRIMARY,
            fg_color=BG_SURFACE, corner_radius=7
        )
        self.train_progress.set(0)
        self.train_progress.pack(side='left', fill='x', expand=True, padx=(0, 10))

        self.progress_label = ctk.CTkLabel(
            ctrl_frame, text="0%",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_PRIMARY
        )
        self.progress_label.pack(side='left')

        # Stats cards + Plots
        bottom_frame = ctk.CTkFrame(tab, fg_color='transparent')
        bottom_frame.pack(fill='both', expand=True, padx=10, pady=(5, 10))

        # Stats cards row
        stats_frame = ctk.CTkFrame(bottom_frame, fg_color='transparent')
        stats_frame.pack(fill='x', pady=(0, 5))

        self.stat_cards = {}
        card_configs = [
            ('generation', 'Generation', '0 / 100', ACCENT_BLUE, '🔄'),
            ('best_fitness', 'Best Fitness', '—', ACCENT_PRIMARY, '🏆'),
            ('avg_fitness', 'Avg Fitness', '—', ACCENT_YELLOW, '📈'),
            ('best_accuracy', 'Best Accuracy', '—', ACCENT_GREEN, '🎯'),
            ('mutation_rate', 'Mutation Rate', '—', ACCENT_PURPLE, '🧬'),
            ('elapsed', 'Elapsed', '—', ACCENT_CYAN, '⏱️'),
            ('remaining', 'ETA', '—', TEXT_SECONDARY, '⏳'),
            ('pop_size', 'Population', '—', ACCENT_BLUE, '👥'),
        ]

        for i, (key, title, default, color, icon) in enumerate(card_configs):
            card = self._create_stat_card(stats_frame, f"{icon} {title}", default, color)
            card.grid(row=0, column=i, padx=3, pady=3, sticky='ew')
            stats_frame.grid_columnconfigure(i, weight=1)
            self.stat_cards[key] = card

        # Plot area
        plot_frame = ctk.CTkFrame(bottom_frame, fg_color=BG_CARD,
                                   corner_radius=10, border_width=1,
                                   border_color=BORDER_COLOR)
        plot_frame.pack(fill='both', expand=True, pady=(3, 0))

        self.training_plots = TrainingPlots(plot_frame)

    def _create_stat_card(self, parent, title, value, color):
        """Create a premium stat display card."""
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=10,
                           border_width=1, border_color=BORDER_COLOR)

        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=9),
                     text_color=TEXT_MUTED).pack(padx=10, pady=(8, 0))

        value_label = ctk.CTkLabel(card, text=value,
                                    font=ctk.CTkFont(size=14, weight="bold"),
                                    text_color=color)
        value_label.pack(padx=10, pady=(2, 8))

        card.value_label = value_label
        return card

    def _build_hyperparameter_controls(self, parent):
        """Build adjustable hyperparameter controls."""
        hyper_frame = ctk.CTkFrame(parent, fg_color=BG_CARD,
                                    corner_radius=10, border_width=1,
                                    border_color=BORDER_COLOR)
        hyper_frame.pack(fill='x', pady=(0, 5))

        inner = ctk.CTkFrame(hyper_frame, fg_color='transparent')
        inner.pack(fill='x', padx=15, pady=10)

        ctk.CTkLabel(
            inner, text="⚙️  Hyperparameters",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_PRIMARY
        ).grid(row=0, column=0, columnspan=8, sticky='w', pady=(0, 8))

        # Row 1: Population, Generations, Batch Size, Architecture display
        self._hp_pop_size = self._create_hp_entry(
            inner, "Population:", "80", row=1, col=0)
        self._hp_generations = self._create_hp_entry(
            inner, "Generations:", "150", row=1, col=2)
        self._hp_batch_size = self._create_hp_entry(
            inner, "Batch Size:", "2000", row=1, col=4)

        ctk.CTkLabel(inner, text="Architecture:",
                     font=ctk.CTkFont(size=10),
                     text_color=TEXT_MUTED).grid(row=1, column=6, sticky='e', padx=(10, 5))
        ctk.CTkLabel(inner, text="784 → 128 → 64 → 47",
                     font=ctk.CTkFont(family="Consolas", size=10, weight="bold"),
                     text_color=ACCENT_CYAN).grid(row=1, column=7, sticky='w')

        # Row 2: Mutation, Crossover, Elitism
        self._hp_mutation = self._create_hp_entry(
            inner, "Mutation Rate:", "0.02", row=2, col=0)
        self._hp_crossover = self._create_hp_entry(
            inner, "Crossover Prob:", "0.85", row=2, col=2)
        self._hp_elitism = self._create_hp_entry(
            inner, "Elitism %:", "0.1", row=2, col=4)

        # Row 3: Selection & Crossover method + Adaptive
        ctk.CTkLabel(inner, text="Selection:",
                     font=ctk.CTkFont(size=10),
                     text_color=TEXT_SECONDARY).grid(row=3, column=0, sticky='e', padx=(0, 5))

        self._hp_selection = ctk.CTkComboBox(
            inner, values=["tournament", "roulette"],
            width=120, height=28, font=ctk.CTkFont(size=10),
            fg_color=BG_SURFACE, border_color=BORDER_COLOR,
            dropdown_fg_color=BG_CARD, dropdown_hover_color=BG_CARD_HOVER,
        )
        self._hp_selection.set("tournament")
        self._hp_selection.grid(row=3, column=1, padx=(0, 10), sticky='w')

        ctk.CTkLabel(inner, text="Crossover:",
                     font=ctk.CTkFont(size=10),
                     text_color=TEXT_SECONDARY).grid(row=3, column=2, sticky='e', padx=(0, 5))

        self._hp_crossover_method = ctk.CTkComboBox(
            inner, values=["uniform", "single_point", "arithmetic"],
            width=120, height=28, font=ctk.CTkFont(size=10),
            fg_color=BG_SURFACE, border_color=BORDER_COLOR,
            dropdown_fg_color=BG_CARD, dropdown_hover_color=BG_CARD_HOVER,
        )
        self._hp_crossover_method.set("uniform")
        self._hp_crossover_method.grid(row=3, column=3, padx=(0, 10), sticky='w')

        self._hp_adaptive = ctk.CTkCheckBox(
            inner, text="Adaptive Mutation",
            font=ctk.CTkFont(size=10), text_color=TEXT_SECONDARY,
            fg_color=ACCENT_PRIMARY, hover_color="#c23152",
            checkmark_color=TEXT_PRIMARY
        )
        self._hp_adaptive.select()
        self._hp_adaptive.grid(row=3, column=4, columnspan=2, sticky='w', padx=(0, 10))

    def _create_hp_entry(self, parent, label, default, row, col):
        """Create a labeled hyperparameter entry."""
        ctk.CTkLabel(parent, text=label, font=ctk.CTkFont(size=10),
                     text_color=TEXT_SECONDARY).grid(
            row=row, column=col, sticky='e', padx=(0, 5), pady=3)

        entry = ctk.CTkEntry(parent, width=85, height=28,
                             font=ctk.CTkFont(size=11),
                             fg_color=BG_SURFACE, border_color=BORDER_COLOR,
                             text_color=TEXT_PRIMARY)
        entry.insert(0, default)
        entry.grid(row=row, column=col + 1, sticky='w', padx=(0, 10), pady=3)
        return entry

    def _on_preset_change(self, preset_name):
        """Apply selected training preset."""
        preset = TRAINING_PRESETS.get(preset_name)
        if not preset:
            return

        self._preset_desc.configure(text=preset.get('description', ''))

        if '🔧 Custom' in preset_name:
            return

        # Apply values to entries
        field_map = {
            'population_size': self._hp_pop_size,
            'num_generations': self._hp_generations,
            'batch_size': self._hp_batch_size,
            'mutation_rate': self._hp_mutation,
            'crossover_rate': self._hp_crossover,
            'elite_fraction': self._hp_elitism,
        }

        for key, entry_widget in field_map.items():
            if key in preset:
                entry_widget.delete(0, 'end')
                entry_widget.insert(0, str(preset[key]))

        if 'selection_method' in preset:
            self._hp_selection.set(preset['selection_method'])
        if 'crossover_method' in preset:
            self._hp_crossover_method.set(preset['crossover_method'])
        if 'adaptive_mutation' in preset:
            if preset['adaptive_mutation']:
                self._hp_adaptive.select()
            else:
                self._hp_adaptive.deselect()

    # ═══════════════════════════════════════════
    # TAB 3: HANDWRITING VERIFICATION
    # ═══════════════════════════════════════════

    def _build_verify_tab(self):
        """Build the handwriting verification tab."""
        tab = self.tab_verify
        tab.grid_columnconfigure(0, weight=0)
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        # Left: Enrollment canvas + controls
        enroll_panel = ctk.CTkFrame(tab, fg_color=BG_CARD, corner_radius=12,
                                     border_width=1, border_color=BORDER_COLOR,
                                     width=360)
        enroll_panel.grid(row=0, column=0, sticky='ns', padx=(10, 8), pady=10)
        enroll_panel.grid_propagate(False)

        ctk.CTkLabel(
            enroll_panel,
            text="🔐  Handwriting Verification",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(15, 3))

        ctk.CTkLabel(
            enroll_panel,
            text="Enroll your handwriting, then verify new samples",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_SECONDARY
        ).pack(padx=15, pady=(0, 8))

        # Profile name
        profile_frame = ctk.CTkFrame(enroll_panel, fg_color='transparent')
        profile_frame.pack(padx=15, fill='x', pady=(0, 5))

        ctk.CTkLabel(profile_frame, text="Profile:",
                     font=ctk.CTkFont(size=11),
                     text_color=TEXT_SECONDARY).pack(side='left')

        self._verify_profile_name = ctk.CTkEntry(
            profile_frame, width=150, height=28,
            font=ctk.CTkFont(size=11),
            fg_color=BG_SURFACE, border_color=BORDER_COLOR,
            text_color=TEXT_PRIMARY, placeholder_text="Your name"
        )
        self._verify_profile_name.pack(side='left', padx=(8, 0))
        self._verify_profile_name.insert(0, "Default")

        # Digit selector for enrollment
        digit_frame = ctk.CTkFrame(enroll_panel, fg_color='transparent')
        digit_frame.pack(padx=15, fill='x', pady=(5, 5))

        ctk.CTkLabel(digit_frame, text="Enrolling digit:",
                     font=ctk.CTkFont(size=11),
                     text_color=TEXT_SECONDARY).pack(side='left')

        try:
            from dataset import get_class_mapping
            chars = list(get_class_mapping().values())
        except ImportError:
            chars = [str(i) for i in range(10)]

        self._verify_digit_var = ctk.StringVar(value=chars[0])
        self._verify_digit_combo = ctk.CTkComboBox(
            digit_frame, values=chars,
            variable=self._verify_digit_var,
            width=70, height=28, font=ctk.CTkFont(size=11),
            fg_color=BG_SURFACE, border_color=BORDER_COLOR,
            dropdown_fg_color=BG_CARD, dropdown_hover_color=BG_CARD_HOVER,
        )
        self._verify_digit_combo.pack(side='left', padx=(8, 0))

        # Verification canvas
        verify_canvas_wrapper = ctk.CTkFrame(enroll_panel, fg_color=BORDER_COLOR,
                                              corner_radius=10)
        verify_canvas_wrapper.pack(padx=15, pady=5)

        self.verify_canvas = tk.Canvas(
            verify_canvas_wrapper,
            width=200, height=200,
            bg='white', cursor='crosshair',
            highlightthickness=2,
            highlightbackground=BORDER_GLOW
        )
        self.verify_canvas.pack(padx=4, pady=4)

        # Verify canvas drawing state
        self._verify_pil = Image.new('RGB', (200, 200), 'white')
        self._verify_draw = ImageDraw.Draw(self._verify_pil)
        self._verify_drawing = False
        self._verify_last_x = None
        self._verify_last_y = None

        self.verify_canvas.bind('<Button-1>', self._verify_start_draw)
        self.verify_canvas.bind('<B1-Motion>', self._verify_do_draw)
        self.verify_canvas.bind('<ButtonRelease-1>', self._verify_stop_draw)

        # Enrollment buttons
        vbtn_frame = ctk.CTkFrame(enroll_panel, fg_color='transparent')
        vbtn_frame.pack(padx=15, fill='x', pady=(5, 3))

        ctk.CTkButton(
            vbtn_frame, text="📝 Enroll Sample",
            command=self._enroll_sample,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=ACCENT_BLUE, hover_color="#3b82f6",
            height=36, corner_radius=8
        ).pack(fill='x', pady=(0, 4))

        ctk.CTkButton(
            vbtn_frame, text="🔍 Verify Handwriting",
            command=self._verify_handwriting,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=ACCENT_GREEN, hover_color="#059669",
            text_color=BG_DARK,
            height=36, corner_radius=8
        ).pack(fill='x', pady=(0, 4))
        
        ctk.CTkButton(
            vbtn_frame, text="🖼️ Auto-Detect from Scan",
            command=self._auto_detect_from_scan,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=ACCENT_PURPLE, hover_color="#7c3aed",
            text_color=BG_DARK,
            height=36, corner_radius=8
        ).pack(fill='x', pady=(0, 4))

        vbtn2_frame = ctk.CTkFrame(enroll_panel, fg_color='transparent')
        vbtn2_frame.pack(padx=15, fill='x', pady=(0, 3))
        vbtn2_frame.grid_columnconfigure(0, weight=1)
        vbtn2_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            vbtn2_frame, text="🗑️ Clear",
            command=self._clear_verify_canvas,
            font=ctk.CTkFont(size=11),
            fg_color=BG_SURFACE, hover_color=BG_CARD_HOVER,
            border_width=1, border_color=BORDER_COLOR,
            height=30, corner_radius=6
        ).grid(row=0, column=0, sticky='ew', padx=(0, 3))

        ctk.CTkButton(
            vbtn2_frame, text="💾 Save Profile",
            command=self._save_verify_profile,
            font=ctk.CTkFont(size=11),
            fg_color=BG_SURFACE, hover_color=BG_CARD_HOVER,
            border_width=1, border_color=BORDER_COLOR,
            height=30, corner_radius=6
        ).grid(row=0, column=1, sticky='ew', padx=(3, 0))

        # Enrollment status
        self._verify_status = ctk.CTkLabel(
            enroll_panel,
            text="No samples enrolled yet",
            font=ctk.CTkFont(size=10),
            text_color=TEXT_MUTED
        )
        self._verify_status.pack(padx=15, pady=(5, 10))

        # Right: Verification results
        results_panel = ctk.CTkFrame(tab, fg_color=BG_CARD, corner_radius=12,
                                      border_width=1, border_color=BORDER_COLOR)
        results_panel.grid(row=0, column=1, sticky='nsew', padx=(0, 10), pady=10)

        ctk.CTkLabel(
            results_panel,
            text="📋  Verification Results",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(15, 5))

        # Result display
        self._verify_result_frame = ctk.CTkFrame(results_panel, fg_color=BG_SURFACE,
                                                   corner_radius=12, border_width=1,
                                                   border_color=BORDER_COLOR)
        self._verify_result_frame.pack(padx=15, pady=10, fill='x')

        self._verify_result_icon = ctk.CTkLabel(
            self._verify_result_frame,
            text="❓",
            font=ctk.CTkFont(size=48),
        )
        self._verify_result_icon.pack(pady=(15, 5))

        self._verify_result_text = ctk.CTkLabel(
            self._verify_result_frame,
            text="Draw a digit and click 'Verify' to check",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=TEXT_SECONDARY
        )
        self._verify_result_text.pack(padx=20, pady=(0, 5))

        self._verify_score_text = ctk.CTkLabel(
            self._verify_result_frame,
            text="",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_MUTED
        )
        self._verify_score_text.pack(padx=20, pady=(0, 15))

        # Enrolled profiles list
        ctk.CTkLabel(
            results_panel,
            text="📚  Enrolled Profiles",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=TEXT_PRIMARY
        ).pack(padx=15, pady=(10, 5), anchor='w')

        self._profiles_list_frame = ctk.CTkScrollableFrame(
            results_panel, fg_color=BG_SURFACE,
            corner_radius=8, border_width=1,
            border_color=BORDER_COLOR
        )
        self._profiles_list_frame.pack(padx=15, pady=(0, 15), fill='both', expand=True)

        self._update_profiles_list()

    # ═══════════════════════════════════════════
    # TAB 4: ANALYSIS
    # ═══════════════════════════════════════════

    def _build_analysis_tab(self):
        """Build the analysis tab."""
        tab = self.tab_analysis

        # Top buttons row
        btn_frame = ctk.CTkFrame(tab, fg_color='transparent')
        btn_frame.pack(fill='x', padx=10, pady=(10, 5))

        ctk.CTkButton(
            btn_frame, text="📊 Compare vs Random",
            command=self._compare_with_random,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=ACCENT_BLUE, hover_color="#3b82f6",
            height=38, corner_radius=8, width=200
        ).pack(side='left', padx=(0, 8))

        ctk.CTkButton(
            btn_frame, text="🔢 Generate Confusion Matrix",
            command=self._generate_confusion_matrix,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=ACCENT_PURPLE, hover_color="#7c3aed",
            height=38, corner_radius=8, width=250
        ).pack(side='left', padx=(0, 8))

        ctk.CTkButton(
            btn_frame, text="💾 Export Training Plots",
            command=self._export_training_plots,
            font=ctk.CTkFont(size=12),
            fg_color=BG_CARD, hover_color=BG_CARD_HOVER,
            border_width=1, border_color=BORDER_COLOR,
            height=38, corner_radius=8, width=200
        ).pack(side='left', padx=(0, 8))

        # Analysis results area
        self._analysis_frame = ctk.CTkFrame(tab, fg_color=BG_CARD,
                                             corner_radius=12, border_width=1,
                                             border_color=BORDER_COLOR)
        self._analysis_frame.pack(fill='both', expand=True, padx=10, pady=(5, 10))

        self._analysis_text = ctk.CTkLabel(
            self._analysis_frame,
            text="Click a button above to generate analysis.\n\n"
                 "• Compare vs Random — See how much the GA training improved accuracy\n"
                 "• Confusion Matrix — See which digits get confused with each other\n"
                 "• Export Plots — Save training curves as PNG images",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_SECONDARY,
            justify='left'
        )
        self._analysis_text.pack(padx=30, pady=30)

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

            self.draw_canvas.create_oval(
                x - r, y - r, x + r, y + r,
                fill='black', outline='black'
            )

            if self.last_x is not None:
                self.draw_canvas.create_line(
                    self.last_x, self.last_y, x, y,
                    width=self.brush_size, fill='black',
                    capstyle='round', joinstyle='round'
                )
                self.pil_draw.line(
                    [self.last_x, self.last_y, x, y],
                    fill='black', width=self.brush_size
                )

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
        # Update 28×28 preview
        self._update_preview()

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
            prob_lbl.configure(text="0.0%")

        # Clear preview properly by generating a blank 28x28 image
        self._update_preview()

    def _update_preview(self):
        """Update the 28×28 preview showing what the NN sees."""
        try:
            input_vector = preprocess_canvas_image(self.pil_image)
            
            # Convert to 28×28 image for display (even if empty, it will be all black)
            img_28 = (input_vector.reshape(28, 28) * 255).astype(np.uint8)
            pil_28 = Image.fromarray(img_28, mode='L')
            # Scale up to 56×56 for visibility
            pil_56 = pil_28.resize((56, 56), Image.NEAREST)
            ctk_img = ctk.CTkImage(light_image=pil_56, dark_image=pil_56, size=(56, 56))

            self.preview_label.configure(image=ctk_img, text="")
            self.preview_label._image_ref = ctk_img  # Prevent garbage collection
        except Exception:
            pass

    # ══════════════════════════════════════════
    # VERIFY CANVAS DRAWING
    # ══════════════════════════════════════════

    def _verify_start_draw(self, event):
        self._verify_drawing = True
        self._verify_last_x = event.x
        self._verify_last_y = event.y

    def _verify_do_draw(self, event):
        if self._verify_drawing:
            x, y = event.x, event.y
            r = 8

            self.verify_canvas.create_oval(
                x - r, y - r, x + r, y + r,
                fill='black', outline='black'
            )

            if self._verify_last_x is not None:
                self.verify_canvas.create_line(
                    self._verify_last_x, self._verify_last_y, x, y,
                    width=16, fill='black',
                    capstyle='round', joinstyle='round'
                )
                self._verify_draw.line(
                    [self._verify_last_x, self._verify_last_y, x, y],
                    fill='black', width=16
                )

            self._verify_draw.ellipse(
                [x - r, y - r, x + r, y + r],
                fill='black'
            )

            self._verify_last_x = x
            self._verify_last_y = y

    def _verify_stop_draw(self, event):
        self._verify_drawing = False
        self._verify_last_x = None
        self._verify_last_y = None

    def _clear_verify_canvas(self):
        """Clear the verification canvas."""
        self.verify_canvas.delete('all')
        self._verify_pil = Image.new('RGB', (200, 200), 'white')
        self._verify_draw = ImageDraw.Draw(self._verify_pil)

    # ══════════════════════════════════════════
    # PREDICTION
    # ══════════════════════════════════════════

    def _on_accuracy_mode_change(self, value):
        """Handle accuracy mode toggle change."""
        self.accuracy_mode = (value == "🔬 Accurate")
        if self.accuracy_mode:
            self._accuracy_hint.configure(
                text="TTA ensemble (24 augmentations) — slower but much more accurate")
        else:
            self._accuracy_hint.configure(
                text="Single-pass prediction — fast but less accurate")

    def _predict(self):
        """Process the canvas drawing and make a prediction."""
        if self.neural_network is None:
            self._show_toast("No Model Loaded — Train or load a model first", "warning")
            return

        input_vector = preprocess_canvas_image(self.pil_image)

        if np.max(input_vector) < 0.01:
            self._show_toast("Canvas is empty — Draw a digit first!", "warning")
            return

        if self.accuracy_mode:
            # TTA Ensemble: generate augmented versions and average predictions
            augmented = generate_tta_augmentations(self.pil_image, num_augmentations=24)
            predicted_class, confidence, probabilities = \
                self.neural_network.predict_with_tta(augmented)
        else:
            # Fast mode: single-pass prediction
            predicted_class, confidence, probabilities = self.neural_network.predict(input_vector)

        # Update digit display
        try:
            from dataset import get_class_mapping
            class_map = get_class_mapping()
        except ImportError:
            class_map = {i: str(i) for i in range(10)}

        self.digit_display.configure(
            text=class_map.get(predicted_class, str(predicted_class)),
            text_color=ACCENT_PRIMARY
        )

        # Update confidence with color coding
        if confidence > 0.7:
            conf_color = ACCENT_GREEN
        elif confidence > 0.4:
            conf_color = ACCENT_YELLOW
        else:
            conf_color = ACCENT_PRIMARY
        self.confidence_label.configure(
            text=f"Confidence: {confidence * 100:.1f}%",
            text_color=conf_color
        )

        # Update per-class probability bars (Top 10)
        top_indices = np.argsort(probabilities)[::-1][:10]
        for i, idx in enumerate(top_indices):
            digit_lbl, bar_fill, prob_lbl = self.prob_labels[i]
            prob = probabilities[idx]
            
            digit_lbl.configure(text=class_map.get(idx, str(idx)))
            prob_lbl.configure(text=f"{prob * 100:.1f}%")
            bar_fill.place_configure(relwidth=max(0.01, prob))

            if idx == predicted_class:
                digit_lbl.configure(text_color=ACCENT_PRIMARY)
                prob_lbl.configure(text_color=ACCENT_PRIMARY)
                bar_fill.configure(fg_color=ACCENT_PRIMARY)
            else:
                digit_lbl.configure(text_color=TEXT_SECONDARY)
                prob_lbl.configure(text_color=TEXT_SECONDARY)
                bar_fill.configure(fg_color=ACCENT_BLUE)

        # Update histogram
        self.prob_histogram.update(probabilities, predicted_class)

        # Update preview
        self._update_preview()

    def _load_external_image(self):
        """Load an external image file for prediction."""
        filepath = filedialog.askopenfilename(
            title="Select Handwriting Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.gif"),
                ("All files", "*.*")
            ]
        )
        if not filepath:
            return

        if self.neural_network is None:
            self._show_toast("No Model Loaded — Train or load first", "warning")
            return

        try:
            input_vector = preprocess_external_image(filepath)
            if np.max(input_vector) < 0.01:
                self._show_toast("Image appears blank after processing", "warning")
                return

            if self.accuracy_mode:
                # TTA for external images too
                augmented = generate_tta_augmentations_from_vector(
                    input_vector, num_augmentations=16)
                predicted_class, confidence, probabilities = \
                    self.neural_network.predict_with_tta(augmented)
            else:
                predicted_class, confidence, probabilities = \
                    self.neural_network.predict(input_vector)

            try:
                from dataset import get_class_mapping
                class_map = get_class_mapping()
            except ImportError:
                class_map = {i: str(i) for i in range(10)}

            self.digit_display.configure(text=class_map.get(predicted_class, str(predicted_class)), text_color=ACCENT_PRIMARY)
            conf_color = ACCENT_GREEN if confidence > 0.7 else ACCENT_YELLOW if confidence > 0.4 else ACCENT_PRIMARY
            self.confidence_label.configure(
                text=f"Confidence: {confidence * 100:.1f}%",
                text_color=conf_color
            )

            top_indices = np.argsort(probabilities)[::-1][:10]
            for i, idx in enumerate(top_indices):
                digit_lbl, bar_fill, prob_lbl = self.prob_labels[i]
                prob = probabilities[idx]
                digit_lbl.configure(text=class_map.get(idx, str(idx)))
                prob_lbl.configure(text=f"{prob * 100:.1f}%")
                bar_fill.place_configure(relwidth=max(0.01, prob))
                if idx == predicted_class:
                    digit_lbl.configure(text_color=ACCENT_PRIMARY)
                    prob_lbl.configure(text_color=ACCENT_PRIMARY)
                    bar_fill.configure(fg_color=ACCENT_PRIMARY)
                else:
                    digit_lbl.configure(text_color=TEXT_SECONDARY)
                    prob_lbl.configure(text_color=TEXT_SECONDARY)
                    bar_fill.configure(fg_color=ACCENT_BLUE)

            self.prob_histogram.update(probabilities, predicted_class)

            # Show preview of what the NN sees
            img_28 = (input_vector.reshape(28, 28) * 255).astype(np.uint8)
            pil_28 = Image.fromarray(img_28, mode='L')
            pil_56 = pil_28.resize((56, 56), Image.NEAREST)
            ctk_img = ctk.CTkImage(light_image=pil_56, dark_image=pil_56, size=(56, 56))
            self.preview_label.configure(image=ctk_img, text="")
            self.preview_label._image_ref = ctk_img

            self._show_toast(f"Predicted: {predicted_class} ({confidence*100:.1f}%)", "success")

        except Exception as e:
            self._show_toast(f"Error processing image: {e}", "error")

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
                'adaptive_mutation': bool(self._hp_adaptive.get()),
            }
        except ValueError as e:
            self._show_toast(f"Invalid parameter: {e}", "error")
            return None

    def _load_dataset(self):
        """Load EMNIST dataset if not already loaded."""
        if self.dataset_loaded:
            return True

        self.status_label.configure(text="● Loading EMNIST...", text_color=ACCENT_YELLOW)
        self.update_idletasks()

        try:
            from dataset import load_emnist
            (self.X_train, _, self.y_train_onehot,
             self.X_test, self.y_test, self.y_test_onehot) = load_emnist()
            self.dataset_loaded = True
            self.status_label.configure(text="● Dataset Ready", text_color=ACCENT_GREEN)
            return True
        except Exception as e:
            self._show_toast(f"Dataset Error: {e}", "error")
            self.status_label.configure(text="● Error", text_color=ACCENT_PRIMARY)
            return False

    def _start_training(self):
        """Start GA training in a background thread."""
        if self.is_training:
            self._show_toast("Training is already in progress", "warning")
            return

        params = self._get_hyperparameters()
        if params is None:
            return

        if not self._load_dataset():
            return

        self.is_training = True
        self.train_btn.configure(state='disabled')
        self.stop_btn.configure(state='normal')
        self.status_label.configure(text="● Training...", text_color=ACCENT_YELLOW)
        self.train_progress.set(0)

        # Update population size display
        self.stat_cards['pop_size'].value_label.configure(
            text=str(params['population_size']))

        # Create GA instance
        self.ga = GeneticAlgorithm(
            architecture=[784, 128, 64, 47],
            population_size=params['population_size'],
            elite_fraction=params['elite_fraction'],
            mutation_rate=params['mutation_rate'],
            crossover_rate=params['crossover_rate'],
            selection_method=params['selection_method'],
            crossover_method=params['crossover_method'],
            adaptive_mutation=params['adaptive_mutation'],
            batch_size=params['batch_size'],
            n_workers=0,
        )

        num_gens = params['num_generations']

        def training_thread():
            try:
                self.ga.initialize_population()

                def on_generation(stats, ga):
                    self.after(0, self._update_dashboard, stats, num_gens)

                best = self.ga.train(
                    self.X_train, self.y_train_onehot,
                    num_generations=num_gens,
                    callback=on_generation
                )

                weights, biases = best.decode()
                self.neural_network = NeuralNetwork([784, 128, 64, 47], weights, biases)

                test_acc, test_loss = self.neural_network.evaluate(
                    self.X_test, self.y_test_onehot)

                self.after(0, self._training_complete, test_acc, test_loss)

            except Exception as e:
                self.after(0, self._training_error, str(e))

        self.training_thread = threading.Thread(target=training_thread, daemon=True)
        self.training_thread.start()

    def _update_dashboard(self, stats, total_gens):
        """Update the training dashboard with new generation stats."""
        try:
            gen = stats['generation']
            progress = gen / total_gens if total_gens > 0 else 0

            self.train_progress.set(progress)
            self.progress_label.configure(text=f"{progress*100:.0f}%")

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
        except Exception:
            pass  # Guard against update after window close

    def _training_complete(self, test_acc, test_loss):
        """Handle training completion."""
        self.is_training = False
        self.train_btn.configure(state='normal')
        self.stop_btn.configure(state='disabled')
        self.train_progress.set(1.0)
        self.progress_label.configure(text="100%")
        self.status_label.configure(
            text=f"● Trained ({test_acc*100:.1f}%)",
            text_color=ACCENT_GREEN
        )
        self.model_info_label.configure(
            text=f"Params: {self.neural_network.get_total_params():,}  |  "
                 f"Loss: {test_loss:.4f}"
        )
        self._show_toast(
            f"✅ Training Complete! Test Accuracy: {test_acc*100:.2f}%  |  "
            f"Loss: {test_loss:.4f}  —  Don't forget to save!",
            "success"
        )

    def _training_error(self, error_msg):
        """Handle training error."""
        self.is_training = False
        self.train_btn.configure(state='normal')
        self.stop_btn.configure(state='disabled')
        self.status_label.configure(text="● Error", text_color=ACCENT_PRIMARY)
        self._show_toast(f"Training Error: {error_msg}", "error")

    def _stop_training(self):
        """Stop the current training run."""
        if self.ga:
            self.ga.stop_training()
        self.stop_btn.configure(state='disabled')
        self._show_toast("⏹ Stopping after current generation...", "warning")

    # ══════════════════════════════════════════
    # MODEL SAVE / LOAD
    # ══════════════════════════════════════════

    def _save_model(self):
        """Save the current model to disk."""
        if self.neural_network is None:
            self._show_toast("No model to save. Train a model first.", "warning")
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

        self._show_toast(f"💾 Model saved to {filepath}", "success")

    def _load_model(self):
        """Load a model from disk."""
        filepath = get_default_model_path()

        if not model_exists(filepath):
            self._show_toast(f"No saved model found at {filepath}", "warning")
            return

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
            self.model_info_label.configure(
                text=f"Arch: {' → '.join(map(str, architecture))}  |  "
                     f"Params: {self.neural_network.get_total_params():,}"
            )
            self._show_toast(f"📂 Model loaded! Architecture: {' → '.join(map(str, architecture))}{acc_str}", "success")
        except Exception as e:
            self._show_toast(f"Load Error: {e}", "error")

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
                self.model_info_label.configure(
                    text=f"Params: {self.neural_network.get_total_params():,}"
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
    # HANDWRITING VERIFICATION
    # ══════════════════════════════════════════

    def _enroll_sample(self):
        """Enroll a handwriting sample from the verify canvas."""
        if self.neural_network is None:
            self._show_toast("Train or load a model first for verification", "warning")
            return

        profile_name = self._verify_profile_name.get().strip()
        if not profile_name:
            self._show_toast("Enter a profile name first", "warning")
            return

        digit = int(self._verify_digit_var.get())

        # Preprocess the verify canvas
        input_vector = preprocess_canvas_image(self._verify_pil)
        if np.max(input_vector) < 0.01:
            self._show_toast("Draw a digit on the canvas first", "warning")
            return

        # Extract feature vector
        feature_vector = self.neural_network.get_feature_vector(input_vector)

        # Enroll
        self.verifier.enroll_sample(profile_name, digit, feature_vector)

        profile = self.verifier.get_profile(profile_name)
        total = profile.get_sample_count()
        digit_count = len(profile.features[digit])

        self._verify_status.configure(
            text=f"✅ Enrolled digit {digit} (sample #{digit_count}) — Total: {total} samples",
            text_color=ACCENT_GREEN
        )

        self._clear_verify_canvas()
        self._update_profiles_list()
        self._show_toast(f"📝 Enrolled digit {digit} for '{profile_name}'", "success")

    def _verify_handwriting(self):
        """Verify a handwriting sample against enrolled profiles."""
        if self.neural_network is None:
            self._show_toast("Train or load a model first", "warning")
            return

        if not self.verifier.get_profile_names():
            self._show_toast("No profiles enrolled yet", "warning")
            return

        input_vector = preprocess_canvas_image(self._verify_pil)
        if np.max(input_vector) < 0.01:
            self._show_toast("Draw a digit on the canvas first", "warning")
            return

        # Get predicted digit
        predicted_class, confidence, _ = self.neural_network.predict(input_vector)

        # Extract features
        feature_vector = self.neural_network.get_feature_vector(input_vector)

        # Get selected profile
        profile_name = self._verify_profile_name.get().strip()

        # Verify against the selected profile using same-digit comparison
        is_match, score, details = self.verifier.verify(
            feature_vector, profile_name, digit=predicted_class
        )

        # Also try all-digit comparison if same-digit has few samples
        if details.get('num_samples', 0) < 2:
            is_match_all, score_all, details_all = self.verifier.verify(
                feature_vector, profile_name, digit=None
            )
            if details_all.get('num_samples', 0) > details.get('num_samples', 0):
                is_match = is_match_all
                score = score_all
                details = details_all

        # Update result display
        if 'error' in details:
            self._verify_result_icon.configure(text="⚠️")
            self._verify_result_text.configure(
                text=details['error'],
                text_color=ACCENT_YELLOW
            )
            self._verify_score_text.configure(text="")
        elif is_match:
            self._verify_result_icon.configure(text="✅")
            self._verify_result_text.configure(
                text=f"Same Handwriting Detected!  (Digit: {predicted_class})",
                text_color=ACCENT_GREEN
            )
            self._verify_score_text.configure(
                text=f"Similarity: {score*100:.1f}%  |  Cosine: {details.get('avg_cosine', 0)*100:.1f}%  |  "
                     f"Samples compared: {details.get('num_samples', 0)}",
                text_color=TEXT_SECONDARY
            )
        else:
            self._verify_result_icon.configure(text="❌")
            self._verify_result_text.configure(
                text=f"Different Handwriting  (Digit: {predicted_class})",
                text_color=ACCENT_PRIMARY
            )
            self._verify_score_text.configure(
                text=f"Similarity: {score*100:.1f}%  |  Threshold: {details.get('threshold', 0.6)*100:.0f}%  |  "
                     f"Samples compared: {details.get('num_samples', 0)}",
                text_color=TEXT_SECONDARY
            )

    def _save_verify_profile(self):
        """Save the current verification profile."""
        profile_name = self._verify_profile_name.get().strip()
        if not profile_name:
            self._show_toast("Enter a profile name first", "warning")
            return

        if self.verifier.save_profile(profile_name):
            self._show_toast(f"💾 Profile '{profile_name}' saved!", "success")
        else:
            self._show_toast(f"No profile '{profile_name}' to save", "warning")

    def _auto_detect_from_scan(self):
        """Load a scanned image and automatically detect which enrolled writer it matches."""
        if self.neural_network is None:
            self._show_toast("Train or load a model first", "warning")
            return

        if not self.verifier.get_profile_names():
            self._show_toast("No profiles enrolled yet", "warning")
            return

        from tkinter import filedialog
        filepath = filedialog.askopenfilename(
            title="Select Handwriting Scan for Auto-Detect",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.gif"),
                ("All files", "*.*")
            ]
        )
        if not filepath:
            return

        try:
            from preprocess import preprocess_external_image
            import numpy as np
            input_vector = preprocess_external_image(filepath)
            
            if np.max(input_vector) < 0.01:
                self._show_toast("Image appears blank after processing", "warning")
                return

            self._clear_verify_canvas()
            
            # Display the processed image on the verification canvas for feedback
            img_28 = (input_vector.reshape(28, 28) * 255).astype(np.uint8)
            from PIL import Image, ImageDraw
            pil_28 = Image.fromarray(img_28, mode='L')
            self._verify_pil = pil_28.resize((200, 200), Image.NEAREST).convert('RGB')
            self._verify_draw = ImageDraw.Draw(self._verify_pil)
            
            import customtkinter as ctk
            import tkinter as tk
            from PIL import ImageTk
            tk_img = ImageTk.PhotoImage(self._verify_pil)
            self.verify_canvas.create_image(100, 100, image=tk_img)
            self.verify_canvas._tk_img_ref = tk_img # prevent garbage collection

            # Get predicted character
            predicted_class, confidence, _ = self.neural_network.predict(input_vector)
            
            try:
                from dataset import get_class_mapping
                class_map = get_class_mapping()
                char_str = class_map.get(predicted_class, str(predicted_class))
            except ImportError:
                char_str = str(predicted_class)

            # Extract features
            feature_vector = self.neural_network.get_feature_vector(input_vector)

            # Check against all profiles
            self.status_label.configure(text="● Detecting writer...", text_color="#ffd60a")
            self.update_idletasks()
            
            # Use same-digit comparison
            results = self.verifier.verify_against_all(feature_vector, digit=predicted_class)
            
            self.status_label.configure(text="● Ready", text_color="#53d769")

            if not results:
                self._show_toast("Could not perform detection", "error")
                return

            best_match_name, is_match, score, details = results[0]

            if is_match:
                self._verify_result_icon.configure(text="🎯")
                self._verify_result_text.configure(
                    text=f"Auto-Detected: {best_match_name}",
                    text_color="#53d769"
                )
                self._verify_score_text.configure(
                    text=f"Character: '{char_str}' | Similarity: {score*100:.1f}% | Samples compared: {details.get('num_samples', 0)}",
                    text_color="#e0e0e0"
                )
                self._show_toast(f"Writer matched: {best_match_name}", "success")
            else:
                self._verify_result_icon.configure(text="❓")
                self._verify_result_text.configure(
                    text=f"Unknown Writer (Closest: {best_match_name})",
                    text_color="#ffd60a"
                )
                self._verify_score_text.configure(
                    text=f"Character: '{char_str}' | Max Similarity: {score*100:.1f}% (Required: {self.verifier.similarity_threshold*100:.0f}%)",
                    text_color="#e0e0e0"
                )
                
        except Exception as e:
            self._show_toast(f"Error processing scan: {e}", "error")

    def _update_profiles_list(self):
        """Update the enrolled profiles display list."""
        # Clear existing
        for widget in self._profiles_list_frame.winfo_children():
            widget.destroy()

        profiles = self.verifier.get_profile_names()
        if not profiles:
            ctk.CTkLabel(
                self._profiles_list_frame,
                text="No profiles enrolled yet.\nUse the canvas on the left to enroll samples.",
                font=ctk.CTkFont(size=11),
                text_color=TEXT_MUTED
            ).pack(padx=15, pady=15)
            return

        for name in profiles:
            profile = self.verifier.get_profile(name)
            counts = profile.get_digit_counts()
            total = profile.get_sample_count()
            enrolled_digits = profile.get_enrolled_digits()

            row = ctk.CTkFrame(self._profiles_list_frame, fg_color=BG_CARD,
                               corner_radius=8, border_width=1,
                               border_color=BORDER_COLOR)
            row.pack(fill='x', padx=5, pady=3)

            ctk.CTkLabel(
                row, text=f"👤 {name}",
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=TEXT_PRIMARY
            ).pack(side='left', padx=(10, 5), pady=8)

            ctk.CTkLabel(
                row, text=f"{total} samples  |  Digits: {', '.join(map(str, enrolled_digits))}",
                font=ctk.CTkFont(size=10),
                text_color=TEXT_MUTED
            ).pack(side='left', padx=5)

            ctk.CTkButton(
                row, text="🗑️", width=30, height=24,
                font=ctk.CTkFont(size=10),
                fg_color="transparent", hover_color="#7f1d1d",
                command=lambda n=name: self._delete_profile(n)
            ).pack(side='right', padx=5, pady=4)

    def _delete_profile(self, name):
        """Delete a handwriting profile."""
        self.verifier.delete_profile(name)
        self._update_profiles_list()
        self._show_toast(f"🗑️ Profile '{name}' deleted", "success")

    # ══════════════════════════════════════════
    # ANALYSIS
    # ══════════════════════════════════════════

    def _compare_with_random(self):
        """Compare the evolved network against a random one."""
        if self.neural_network is None:
            self._show_toast("Train or load a model first", "warning")
            return

        if not self._load_dataset():
            return

        self.status_label.configure(text="● Comparing...", text_color=ACCENT_YELLOW)
        self.update_idletasks()

        evolved_acc, evolved_loss = self.neural_network.evaluate(
            self.X_test, self.y_test_onehot)

        random_nn = NeuralNetwork(self.neural_network.architecture)
        random_acc, random_loss = random_nn.evaluate(
            self.X_test, self.y_test_onehot)

        self.status_label.configure(text="● Ready", text_color=ACCENT_GREEN)

        improvement = (evolved_acc - random_acc) * 100

        self._analysis_text.configure(
            text=f"📊  Model Comparison Results\n\n"
                 f"  🧬 Evolved GA Network:\n"
                 f"       Accuracy:  {evolved_acc*100:.2f}%\n"
                 f"       Loss:       {evolved_loss:.4f}\n\n"
                 f"  🎲 Random Network (untrained):\n"
                 f"       Accuracy:  {random_acc*100:.2f}%\n"
                 f"       Loss:       {random_loss:.4f}\n\n"
                 f"  ✅ Improvement:  +{improvement:.2f}% accuracy\n"
                 f"       ({improvement/max(random_acc*100, 0.01):.0f}× better than random)"
        )

    def _generate_confusion_matrix(self):
        """Generate and display a confusion matrix."""
        if self.neural_network is None:
            self._show_toast("Train or load a model first", "warning")
            return

        if not self._load_dataset():
            return

        self.status_label.configure(text="● Computing...", text_color=ACCENT_YELLOW)
        self.update_idletasks()

        # Predict all test samples
        predictions = self.neural_network.predict_batch(self.X_test)
        true_labels = self.y_test

        # Compute confusion matrix
        cm = create_confusion_matrix(true_labels, predictions, num_classes=47)
        
        try:
            from dataset import get_class_mapping
            class_map = get_class_mapping()
        except ImportError:
            class_map = {i: str(i) for i in range(47)}

        lines = [f"\n📊  Model Evaluation (Test Set)\n", "     " + "-" * 65]

        # Per-class accuracy
        class_accs = []
        total_correct = 0
        total_samples = 0
        for i in range(47):
            class_total = np.sum(cm[i])
            class_correct = cm[i][i]
            total_correct += class_correct
            total_samples += class_total
            acc = class_correct / max(class_total, 1)
            if class_total > 0:
                class_accs.append((i, acc, class_correct, class_total))

        overall_acc = total_correct / max(total_samples, 1)
        lines.append(f"  Overall Accuracy:  {overall_acc*100:.2f}%  ({total_correct}/{total_samples})")

        # Sort by lowest accuracy
        class_accs.sort(key=lambda x: x[1])
        
        lines.append("\n\n📉  Lowest Accuracy Classes (Top 10):")
        for i, acc, class_correct, class_total in class_accs[:10]:
            char = class_map.get(i, str(i))
            bar = "█" * int(acc * 30) + "░" * (30 - int(acc * 30))
            lines.append(f"  Char '{char}':  {bar}  {acc*100:.1f}%  ({class_correct}/{class_total})")

        # Most confused pairs
        lines.append("\n\n⚠️  Most Confused Pairs:")
        confused = []
        for i in range(47):
            for j in range(47):
                if i != j and cm[i][j] > 0:
                    confused.append((i, j, cm[i][j]))
        confused.sort(key=lambda x: x[2], reverse=True)
        for true_d, pred_d, count in confused[:15]:
            true_c = class_map.get(true_d, str(true_d))
            pred_c = class_map.get(pred_d, str(pred_d))
            lines.append(f"  '{true_c}' predicted as '{pred_c}':  {count} times")

        self.status_label.configure(text="● Ready", text_color=ACCENT_GREEN)
        self._analysis_text.configure(text="\n".join(lines))

    def _export_training_plots(self):
        """Export training plots as PNG."""
        if not hasattr(self, 'training_plots') or self.training_plots is None:
            self._show_toast("No training data to export", "warning")
            return

        filepath = filedialog.asksaveasfilename(
            title="Save Training Plots",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("All files", "*.*")]
        )

        if filepath:
            try:
                self.training_plots.fig.savefig(filepath, dpi=150, bbox_inches='tight',
                                                 facecolor=self.training_plots.fig.get_facecolor())
                self._show_toast(f"💾 Plots exported to {filepath}", "success")
            except Exception as e:
                self._show_toast(f"Export error: {e}", "error")

    # ══════════════════════════════════════════
    # TOAST NOTIFICATIONS
    # ══════════════════════════════════════════

    def _show_toast(self, message, level="info"):
        """Show a non-blocking toast notification."""
        colors = {
            "info": (ACCENT_BLUE, "#1e3a5f"),
            "success": (ACCENT_GREEN, "#064e3b"),
            "warning": (ACCENT_YELLOW, "#451a03"),
            "error": (ACCENT_PRIMARY, "#450a0a"),
        }
        text_color, bg_color = colors.get(level, colors["info"])

        toast = ctk.CTkFrame(self, fg_color=bg_color, corner_radius=10,
                              border_width=1, border_color=text_color)

        msg_label = ctk.CTkLabel(
            toast, text=message,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=text_color, wraplength=600
        )
        msg_label.pack(padx=15, pady=10, side='left')

        close_btn = ctk.CTkButton(
            toast, text="✕", width=24, height=24,
            font=ctk.CTkFont(size=10),
            fg_color="transparent", hover_color=bg_color,
            text_color=text_color,
            command=lambda: self._dismiss_toast(toast)
        )
        close_btn.pack(padx=(0, 8), pady=10, side='right')

        # Position at bottom-right
        self._toast_widgets.append(toast)
        self._position_toasts()

        # Auto-dismiss after 5 seconds
        self.after(5000, lambda: self._dismiss_toast(toast))

    def _dismiss_toast(self, toast):
        """Dismiss a toast notification."""
        try:
            if toast in self._toast_widgets:
                self._toast_widgets.remove(toast)
            toast.destroy()
            self._position_toasts()
        except Exception:
            pass

    def _position_toasts(self):
        """Position all active toast notifications."""
        try:
            for i, toast in enumerate(self._toast_widgets):
                toast.place(
                    relx=1.0, rely=1.0,
                    x=-20, y=-(20 + i * 55),
                    anchor='se'
                )
        except Exception:
            pass

    # ══════════════════════════════════════════
    # KEYBOARD SHORTCUTS
    # ══════════════════════════════════════════

    def _bind_keyboard_shortcuts(self):
        """Bind keyboard shortcuts."""
        self.bind('<Return>', lambda e: self._predict())
        self.bind('<Delete>', lambda e: self._clear_canvas())
        self.bind('<Control-s>', lambda e: self._save_model())
        self.bind('<Control-t>', lambda e: self._switch_to_train())
        self.bind('<Escape>', lambda e: self._stop_training())

    def _switch_to_train(self):
        """Switch to the training tab."""
        self.tabview.set("  🧬 Train Model  ")

    # ══════════════════════════════════════════
    # WINDOW MANAGEMENT
    # ══════════════════════════════════════════

    def _on_close(self):
        """Handle clean window close, stopping training if active."""
        if self.is_training:
            if self.ga:
                self.ga.stop_training()
            # Give thread a moment to stop
            self.after(500, self._force_close)
        else:
            self.destroy()

    def _force_close(self):
        """Force close the window."""
        try:
            self.destroy()
        except Exception:
            sys.exit(0)
