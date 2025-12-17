import customtkinter as ctk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading
import time
from typing import Callable, List, Tuple
import copy

# Встановлення теми та кольорової схеми
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class PSO:
    """Particle Swarm Optimization алгоритм"""
    
    def __init__(self, 
                 objective_func: Callable,
                 n_particles: int = 30,
                 n_dimensions: int = 10,
                 bounds: Tuple[float, float] = (-100, 100),
                 c1: float = 2.0,
                 c2: float = 2.0,
                 inertia_scheme: str = 'const',
                 w_max: float = 0.9,
                 w_min: float = 0.4,
                 v_max: float = None,
                 max_iterations: int = 1000,
                 seed: int = None,
                 callback=None,
                 save_trajectories: bool = False):
        
        if seed is not None:
            np.random.seed(seed)
        
        self.objective_func = objective_func
        self.n_particles = n_particles
        self.n_dimensions = n_dimensions
        self.bounds = bounds
        self.c1 = c1
        self.c2 = c2
        self.inertia_scheme = inertia_scheme
        self.w_max = w_max
        self.w_min = w_min
        self.max_iterations = max_iterations
        self.callback = callback
        self.save_trajectories = save_trajectories
        
        if v_max is None:
            self.v_max = 0.2 * (bounds[1] - bounds[0])
        else:
            self.v_max = v_max
        
        # Ініціалізація
        self.positions = np.random.uniform(
            bounds[0], bounds[1], 
            (n_particles, n_dimensions)
        )
        
        self.velocities = np.random.uniform(
            -self.v_max, self.v_max,
            (n_particles, n_dimensions)
        )
        
        self.personal_best_positions = self.positions.copy()
        self.personal_best_scores = np.array([
            objective_func(pos) for pos in self.positions
        ])
        
        self.global_best_idx = np.argmin(self.personal_best_scores)
        self.global_best_position = self.personal_best_positions[self.global_best_idx].copy()
        self.global_best_score = self.personal_best_scores[self.global_best_idx]
        
        self.convergence_history = []
        self.n_evaluations = 0
        self.is_running = True
        
        # Збереження траєкторій (тільки для 2D)
        if self.save_trajectories and self.n_dimensions >= 2:
            self.trajectories = [[] for _ in range(n_particles)]
        else:
            self.trajectories = None
        
    def get_inertia_weight(self, iteration: int) -> float:
        if self.inertia_scheme == 'const':
            return 0.7
        elif self.inertia_scheme == 'linear':
            w = self.w_max - (self.w_max - self.w_min) * iteration / self.max_iterations
            return w
        elif self.inertia_scheme == 'random':
            return 0.5 + 0.5 * np.random.random()
        else:
            return 0.7
    
    def update_velocity(self, particle_idx: int, w: float):
        r1 = np.random.random(self.n_dimensions)
        r2 = np.random.random(self.n_dimensions)
        
        cognitive = self.c1 * r1 * (
            self.personal_best_positions[particle_idx] - 
            self.positions[particle_idx]
        )
        
        social = self.c2 * r2 * (
            self.global_best_position - 
            self.positions[particle_idx]
        )
        
        self.velocities[particle_idx] = (
            w * self.velocities[particle_idx] + 
            cognitive + 
            social
        )
        
        self.velocities[particle_idx] = np.clip(
            self.velocities[particle_idx],
            -self.v_max,
            self.v_max
        )
    
    def update_position(self, particle_idx: int):
        self.positions[particle_idx] += self.velocities[particle_idx]
        self.positions[particle_idx] = np.clip(
            self.positions[particle_idx],
            self.bounds[0],
            self.bounds[1]
        )
    
    def optimize(self):
        start_time = time.time()
        
        for iteration in range(self.max_iterations):
            if not self.is_running:
                break
            
            # Збереження траєкторій
            if self.trajectories is not None:
                for i in range(self.n_particles):
                    # Зберігаємо тільки перші 2 координати для візуалізації
                    self.trajectories[i].append(self.positions[i][:2].copy())
            
            w = self.get_inertia_weight(iteration)
            
            for i in range(self.n_particles):
                self.update_velocity(i, w)
                self.update_position(i)
                
                score = self.objective_func(self.positions[i])
                self.n_evaluations += 1
                
                if score < self.personal_best_scores[i]:
                    self.personal_best_scores[i] = score
                    self.personal_best_positions[i] = self.positions[i].copy()
                    
                    if score < self.global_best_score:
                        self.global_best_score = score
                        self.global_best_position = self.positions[i].copy()
            
            self.convergence_history.append(self.global_best_score)
            
            # Callback для оновлення GUI
            if self.callback:
                self.callback(iteration, self.global_best_score, w)
        
        elapsed_time = time.time() - start_time
        
        return self.global_best_position, self.global_best_score, elapsed_time
    
    def stop(self):
        self.is_running = False


def sphere_function(x: np.ndarray) -> float:
    """Сферична функція"""
    return np.sum(x**2)


class PSOApp(ctk.CTk):
    """GUI додаток для PSO"""
    
    def __init__(self):
        super().__init__()
        
        self.title("Particle Swarm Optimization")
        self.geometry("1400x900")
        
        self.pso = None
        self.is_running = False
        self.current_session_results = []  # Результати поточної сесії (останні 10 прогонів)
        self.all_time_results = []  # Всі результати за весь час роботи програми
        self.last_pso_with_trajectories = None
        
        # Створення інтерфейсу
        self.create_widgets()
        
    def create_widgets(self):
        # Головний контейнер
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # === Ліва панель - налаштування ===
        self.left_frame = ctk.CTkFrame(self, width=350, corner_radius=10)
        self.left_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.left_frame.grid_propagate(False)
        
        # Заголовок
        self.title_label = ctk.CTkLabel(
            self.left_frame, 
            text="Налаштування PSO",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.title_label.pack(pady=(20, 10))
        
        # Контейнер з прокруткою
        self.scrollable_frame = ctk.CTkScrollableFrame(self.left_frame, width=320)
        self.scrollable_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Параметри PSO
        self.create_parameter_controls()
        
        # Кнопки керування
        self.create_control_buttons()
        
        # === Права панель - візуалізація ===
        self.right_frame = ctk.CTkFrame(self, corner_radius=10)
        self.right_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 10), pady=10)
        self.right_frame.grid_rowconfigure(0, weight=1)
        self.right_frame.grid_columnconfigure(0, weight=1)
        
        # Вкладки для різних графіків
        self.tabview = ctk.CTkTabview(self.right_frame)
        self.tabview.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        self.tab_current = self.tabview.add("Останні 10 прогонів")
        self.tab_all = self.tabview.add("Всі прогони")
        self.tab_trajectory = self.tabview.add("Траєкторії")
        self.tab_stats = self.tabview.add("Статистика")
        
        # Графік останніх 10 прогонів
        self.setup_current_plot()
        
        # Графік всіх прогонів за весь час
        self.setup_all_runs_plot()
        
        # Графік траєкторій
        self.setup_trajectory_plot()
        
        # Панель статистики
        self.setup_stats_panel()
        
    def create_parameter_controls(self):
        """Створення контролів для параметрів"""
        
        # Схема інерції
        ctk.CTkLabel(
            self.scrollable_frame, 
            text="Схема інерції:",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", pady=(10, 5))
        
        self.inertia_var = ctk.StringVar(value="linear")
        schemes = ["const", "linear", "random"]
        scheme_labels = {
            "const": "Константна (ω=0.7)",
            "linear": "Лінійне спадання (0.9→0.4)",
            "random": "Випадкова (0.5-1.0)"
        }
        
        for scheme in schemes:
            ctk.CTkRadioButton(
                self.scrollable_frame,
                text=scheme_labels[scheme],
                variable=self.inertia_var,
                value=scheme
            ).pack(anchor="w", padx=20)
        
        # Кількість частинок
        self.create_slider("Кількість частинок:", 10, 100, 30, "n_particles")
        
        # Розмірність
        self.create_slider("Розмірність:", 2, 50, 10, "n_dimensions")
        
        # Ітерації
        self.create_slider("Максимум ітерацій:", 100, 2000, 500, "max_iterations")
        
        # c1 коефіцієнт
        self.create_slider("Коефіцієнт c₁:", 0.0, 4.0, 2.0, "c1", resolution=0.1)
        
        # c2 коефіцієнт
        self.create_slider("Коефіцієнт c₂:", 0.0, 4.0, 2.0, "c2", resolution=0.1)
        
        # Seed
        self.create_entry("Seed (випадкове число):", "seed", "42")
        
        # Кількість прогонів
        self.create_slider("Кількість прогонів:", 1, 30, 10, "n_runs")
        
    def create_slider(self, label, from_, to, initial, var_name, resolution=1):
        """Створення слайдера з підписом"""
        frame = ctk.CTkFrame(self.scrollable_frame, fg_color="transparent")
        frame.pack(fill="x", pady=10)
        
        label_widget = ctk.CTkLabel(
            frame, 
            text=label,
            font=ctk.CTkFont(size=12, weight="bold")
        )
        label_widget.pack(anchor="w")
        
        value_label = ctk.CTkLabel(frame, text=str(initial))
        value_label.pack(anchor="e")
        
        slider = ctk.CTkSlider(
            frame,
            from_=from_,
            to=to,
            number_of_steps=int((to - from_) / resolution),
            command=lambda v: value_label.configure(text=f"{v:.1f}" if resolution < 1 else f"{int(v)}")
        )
        slider.set(initial)
        slider.pack(fill="x", pady=5)
        
        setattr(self, var_name, slider)
    
    def create_entry(self, label, var_name, initial):
        """Створення текстового поля"""
        frame = ctk.CTkFrame(self.scrollable_frame, fg_color="transparent")
        frame.pack(fill="x", pady=10)
        
        ctk.CTkLabel(
            frame, 
            text=label,
            font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w")
        
        entry = ctk.CTkEntry(frame, placeholder_text=initial)
        entry.insert(0, initial)
        entry.pack(fill="x", pady=5)
        
        setattr(self, var_name, entry)
    
    def create_control_buttons(self):
        """Створення кнопок керування"""
        button_frame = ctk.CTkFrame(self.left_frame, fg_color="transparent")
        button_frame.pack(side="bottom", fill="x", padx=10, pady=20)
        
        self.start_button = ctk.CTkButton(
            button_frame,
            text="▶️ Запустити",
            command=self.start_optimization,
            font=ctk.CTkFont(size=16, weight="bold"),
            height=45,
            fg_color="#2ecc71",
            hover_color="#27ae60"
        )
        self.start_button.pack(fill="x", pady=5)
        
        self.stop_button = ctk.CTkButton(
            button_frame,
            text="Зупинити",
            command=self.stop_optimization,
            font=ctk.CTkFont(size=16, weight="bold"),
            height=45,
            fg_color="#e74c3c",
            hover_color="#c0392b",
            state="disabled"
        )
        self.stop_button.pack(fill="x", pady=5)
        
        self.clear_button = ctk.CTkButton(
            button_frame,
            text="Очистити всі прогони",
            command=self.clear_all_results,
            font=ctk.CTkFont(size=13),
            height=40,
            fg_color="#95a5a6",
            hover_color="#7f8c8d"
        )
        self.clear_button.pack(fill="x", pady=5)
        
        self.save_button = ctk.CTkButton(
            button_frame,
            text="Зберегти результати",
            command=self.save_results,
            font=ctk.CTkFont(size=14),
            height=40
        )
        self.save_button.pack(fill="x", pady=5)
    
    def setup_current_plot(self):
        """Налаштування графіка останніх 10 прогонів"""
        self.current_fig = Figure(figsize=(10, 6), dpi=100)
        self.current_ax = self.current_fig.add_subplot(111)
        self.current_ax.set_xlabel('Ітерація', fontsize=12)
        self.current_ax.set_ylabel('Значення функції (log)', fontsize=12)
        self.current_ax.set_title('Збіжність останніх 10 прогонів', fontsize=14, fontweight='bold')
        self.current_ax.grid(True, alpha=0.3)
        
        self.current_canvas = FigureCanvasTkAgg(
            self.current_fig,
            master=self.tab_current
        )
        self.current_canvas.draw()
        self.current_canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def setup_all_runs_plot(self):
        """Налаштування графіка всіх прогонів за весь час"""
        self.all_runs_fig = Figure(figsize=(10, 6), dpi=100)
        self.all_runs_ax = self.all_runs_fig.add_subplot(111)
        self.all_runs_ax.set_xlabel('Ітерація', fontsize=12)
        self.all_runs_ax.set_ylabel('Значення функції (log)', fontsize=12)
        self.all_runs_ax.set_title('Збіжність всіх прогонів (за весь час)', fontsize=14, fontweight='bold')
        self.all_runs_ax.grid(True, alpha=0.3)
        
        self.all_runs_canvas = FigureCanvasTkAgg(
            self.all_runs_fig,
            master=self.tab_all
        )
        self.all_runs_canvas.draw()
        self.all_runs_canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def setup_trajectory_plot(self):
        """Налаштування графіка траєкторій"""
        self.trajectory_fig = Figure(figsize=(10, 6), dpi=100)
        self.trajectory_ax = self.trajectory_fig.add_subplot(111)
        self.trajectory_ax.set_xlabel('x₁', fontsize=12)
        self.trajectory_ax.set_ylabel('x₂', fontsize=12)
        self.trajectory_ax.set_title('Траєкторії частинок (2D проекція)', fontsize=14, fontweight='bold')
        self.trajectory_ax.grid(True, alpha=0.3)
        
        # Початкове повідомлення
        self.trajectory_ax.text(0.5, 0.5, 
                               'Траєкторії з\'явиться після запуску оптимізації\n(використовується останній прогон)',
                               ha='center', va='center', fontsize=14,
                               transform=self.trajectory_ax.transAxes)
        
        self.trajectory_canvas = FigureCanvasTkAgg(
            self.trajectory_fig,
            master=self.tab_trajectory
        )
        self.trajectory_canvas.draw()
        self.trajectory_canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def setup_stats_panel(self):
        """Налаштування панелі статистики"""
        stats_frame = ctk.CTkScrollableFrame(self.tab_stats)
        stats_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        self.stats_text = ctk.CTkTextbox(
            stats_frame,
            font=ctk.CTkFont(family="Courier", size=12),
            width=380,
            height=900,
            wrap="word"
        )
        self.stats_text.pack(fill="both", expand=True)
        
        # Початковий текст
        self.stats_text.insert("1.0", "Статистика з'явиться після запуску оптимізації\n\n")
        self.stats_text.configure(state="disabled")
    
    def clear_all_results(self):
        """Очищення всіх збережених результатів"""
        self.all_time_results = []
        
        # Очистка графіка всіх прогонів
        self.all_runs_ax.clear()
        self.all_runs_ax.set_xlabel('Ітерація', fontsize=12)
        self.all_runs_ax.set_ylabel('Значення функції (log)', fontsize=12)
        self.all_runs_ax.set_title('Збіжність всіх прогонів (за весь час)', fontsize=14, fontweight='bold')
        self.all_runs_ax.grid(True, alpha=0.3)
        self.all_runs_ax.text(0.5, 0.5, 'Історія прогонів очищена', 
                             ha='center', va='center', fontsize=14,
                             transform=self.all_runs_ax.transAxes)
        self.all_runs_canvas.draw()
        
        self.show_message("Історія всіх прогонів очищена!")
    
    def start_optimization(self):
        """Запуск оптимізації"""
        if self.is_running:
            return
        
        self.is_running = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        
        # Очистка графіка поточної сесії
        self.current_ax.clear()
        self.current_ax.set_xlabel('Ітерація', fontsize=12)
        self.current_ax.set_ylabel('Значення функції (log)', fontsize=12)
        self.current_ax.set_title('Збіжність останніх 10 прогонів', fontsize=14, fontweight='bold')
        self.current_ax.grid(True, alpha=0.3)
        
        # Запуск в окремому потоці
        thread = threading.Thread(target=self.run_optimization, daemon=True)
        thread.start()
    
    def stop_optimization(self):
        """Зупинка оптимізації"""
        if self.pso:
            self.pso.stop()
        self.is_running = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
    
    def run_optimization(self):
        """Виконання оптимізації"""
        # Отримання параметрів
        inertia_scheme = self.inertia_var.get()
        n_particles = int(self.n_particles.get())
        n_dimensions = int(self.n_dimensions.get())
        max_iterations = int(self.max_iterations.get())
        c1 = float(self.c1.get())
        c2 = float(self.c2.get())
        
        try:
            seed = int(self.seed.get())
        except:
            seed = None
        
        n_runs = int(self.n_runs.get())
        
        # Очищаємо поточну сесію (останні 10 прогонів)
        self.current_session_results = []
        
        for run in range(n_runs):
            if not self.is_running:
                break
            
            # Оновлення статистики
            self.update_stats(f"Виконання прогону {run + 1}/{n_runs}...\n")
            
            # Останній прогон - зберігаємо траєкторії
            save_traj = (run == n_runs - 1)
            
            # Створення PSO
            self.pso = PSO(
                objective_func=sphere_function,
                n_particles=n_particles,
                n_dimensions=n_dimensions,
                bounds=(-100, 100),
                c1=c1,
                c2=c2,
                inertia_scheme=inertia_scheme,
                w_max=0.9,
                w_min=0.4,
                max_iterations=max_iterations,
                seed=seed + run if seed else None,
                v_max=20.0,
                callback=self.update_current_convergence if save_traj else None,
                save_trajectories=save_traj
            )
            
            best_pos, best_score, elapsed_time = self.pso.optimize()
            
            result = {
                'best_score': best_score,
                'best_position': best_pos,
                'history': self.pso.convergence_history.copy(),
                'time': elapsed_time
            }
            
            # Додаємо до поточної сесії
            self.current_session_results.append(result)
            
            # Додаємо до загальної історії
            self.all_time_results.append(copy.deepcopy(result))
            
            # Зберігаємо останній PSO з траєкторіями
            if save_traj:
                self.last_pso_with_trajectories = self.pso
            
            # Оновлення графіків після кожного прогону
            if self.is_running:
                self.after(0, self.plot_current_session)
                self.after(0, self.plot_all_time_runs)
        
        # Фінальні оновлення
        if self.is_running and self.current_session_results:
            self.after(0, self.show_final_stats)
            self.after(0, self.plot_trajectories)
        
        self.is_running = False
        self.after(0, lambda: self.start_button.configure(state="normal"))
        self.after(0, lambda: self.stop_button.configure(state="disabled"))
    
    def update_current_convergence(self, iteration, best_score, w):
        """Оновлення графіка останнього прогону в реальному часі"""
        if iteration % 10 == 0:  # Оновлюємо кожні 10 ітерацій
            self.after(0, lambda: self._update_current_plot(iteration, best_score))
    
    def _update_current_plot(self, iteration, best_score):
        """Внутрішнє оновлення графіка поточного прогону"""
        if hasattr(self.pso, 'convergence_history') and len(self.pso.convergence_history) > 0:
            self.current_ax.clear()
            
            # Малюємо всі попередні прогони з поточної сесії
            for result in self.current_session_results:
                self.current_ax.semilogy(result['history'], alpha=0.4, linewidth=1.5)
            
            # Малюємо поточний прогон
            history = self.pso.convergence_history
            self.current_ax.semilogy(history, 'b-', linewidth=2.5, label='Поточний прогон')
            
            self.current_ax.set_xlabel('Ітерація', fontsize=12)
            self.current_ax.set_ylabel('Значення функції (log)', fontsize=12)
            self.current_ax.set_title(
                f'Останні прогони (Поточна ітерація: {iteration}, Best: {best_score:.2e})',
                fontsize=14, fontweight='bold'
            )
            self.current_ax.grid(True, alpha=0.3)
            self.current_ax.legend(fontsize=10)
            self.current_canvas.draw()
    
    def plot_current_session(self):
        """Відображення останніх 10 прогонів (поточна сесія)"""
        self.current_ax.clear()
        
        # Всі прогони поточної сесії напівпрозорими
        for i, result in enumerate(self.current_session_results):
            self.current_ax.semilogy(
                result['history'],
                alpha=0.5,
                linewidth=1.5,
                label=f'Прогон {i+1}' if len(self.current_session_results) <= 10 else None
            )
        
        # Середня лінія
        if self.current_session_results:
            mean_history = np.mean(
                [r['history'] for r in self.current_session_results],
                axis=0
            )
            self.current_ax.semilogy(
                mean_history,
                'r-',
                linewidth=3,
                label='Середнє'
            )
        
        self.current_ax.set_xlabel('Ітерація', fontsize=12)
        self.current_ax.set_ylabel('Значення функції (log)', fontsize=12)
        self.current_ax.set_title(
            f'Збіжність останніх {len(self.current_session_results)} прогонів',
            fontsize=14, fontweight='bold'
        )
        self.current_ax.grid(True, alpha=0.3)
        
        # Легенда
        if len(self.current_session_results) <= 10:
            self.current_ax.legend(fontsize=9, ncol=2)
        else:
            self.current_ax.legend(['Середнє'], fontsize=10)
        
        self.current_canvas.draw()
    
    def plot_all_time_runs(self):
        """Відображення всіх прогонів за весь час"""
        self.all_runs_ax.clear()
        
        if not self.all_time_results:
            self.all_runs_ax.text(0.5, 0.5, 'Немає даних', 
                                 ha='center', va='center', fontsize=14,
                                 transform=self.all_runs_ax.transAxes)
        else:
            # Всі прогони дуже прозорими (якщо їх багато)
            alpha = 0.3 if len(self.all_time_results) > 20 else 0.5
            
            for result in self.all_time_results:
                self.all_runs_ax.semilogy(
                    result['history'],
                    alpha=alpha,
                    linewidth=1
                )
            
            # Середня лінія товста
            mean_history = np.mean(
                [r['history'] for r in self.all_time_results],
                axis=0
            )
            self.all_runs_ax.semilogy(
                mean_history,
                'r-',
                linewidth=3.5,
                label='Середнє за всіма прогонами'
            )
        
        self.all_runs_ax.set_xlabel('Ітерація', fontsize=12)
        self.all_runs_ax.set_ylabel('Значення функції (log)', fontsize=12)
        self.all_runs_ax.set_title(
            f'Всі прогони за весь час (n={len(self.all_time_results)})',
            fontsize=14, fontweight='bold'
        )
        self.all_runs_ax.grid(True, alpha=0.3)
        self.all_runs_ax.legend(fontsize=11)
        
        self.all_runs_canvas.draw()
    
    def plot_trajectories(self):
        """Відображення траєкторій частинок"""
        if self.last_pso_with_trajectories is None:
            return
        
        if self.last_pso_with_trajectories.trajectories is None:
            return
        
        self.trajectory_ax.clear()
        
        # Контурна карта функції
        x = np.linspace(-100, 100, 200)
        y = np.linspace(-100, 100, 200)
        X, Y = np.meshgrid(x, y)
        Z = X**2 + Y**2
        
        contour = self.trajectory_ax.contour(X, Y, Z, levels=20, alpha=0.3, cmap='viridis')
        self.trajectory_ax.clabel(contour, inline=True, fontsize=8)
        
        # Траєкторії частинок
        trajectories = self.last_pso_with_trajectories.trajectories
        for i, traj in enumerate(trajectories):
            if len(traj) > 0:
                traj = np.array(traj)
                # Траєкторія
                self.trajectory_ax.plot(traj[:, 0], traj[:, 1], 
                                       alpha=0.6, linewidth=1.5)
                # Початкова позиція
                self.trajectory_ax.scatter(traj[0, 0], traj[0, 1], 
                                          c='green', s=60, marker='o', 
                                          edgecolors='black', zorder=5)
                # Кінцева позиція
                self.trajectory_ax.scatter(traj[-1, 0], traj[-1, 1], 
                                          c='red', s=60, marker='s',
                                          edgecolors='black', zorder=5)
        
        # Глобальний мінімум
        self.trajectory_ax.scatter(0, 0, c='yellow', s=300, marker='*', 
                                  edgecolors='black', linewidths=2, 
                                  zorder=10, label='Глобальний мінімум')
        
        self.trajectory_ax.set_xlabel('$x_1$', fontsize=14)
        self.trajectory_ax.set_ylabel('$x_2$', fontsize=14)
        
        scheme_name = self.inertia_var.get().upper()
        self.trajectory_ax.set_title(
            f'Траєкторії частинок (схема: {scheme_name})', 
            fontsize=14, fontweight='bold'
        )
        self.trajectory_ax.grid(True, alpha=0.3)
        self.trajectory_ax.legend(fontsize=11)
        self.trajectory_ax.set_xlim(-100, 100)
        self.trajectory_ax.set_ylim(-100, 100)
        
        self.trajectory_canvas.draw()
    
    def update_stats(self, text):
        """Оновлення текстової статистики"""
        self.stats_text.configure(state="normal")
        self.stats_text.insert("end", text)
        self.stats_text.see("end")
        self.stats_text.configure(state="disabled")
    
    def show_final_stats(self):
        """Відображення фінальної статистики"""
        self.stats_text.configure(state="normal")
        self.stats_text.delete("1.0", "end")
        
        # Статистика поточної сесії
        current_scores = [r['best_score'] for r in self.current_session_results]
        current_times = [r['time'] for r in self.current_session_results]
        
        best_idx = np.argmin(current_scores)
        best_pos = self.current_session_results[best_idx]['best_position']
        
        stats = f"""
{'='*70}
СТАТИСТИКА ОСТАННЬОЇ СЕСІЇ (останні {len(self.current_session_results)} прогонів)
{'='*70}

Схема інерції: {self.inertia_var.get().upper()}
Кількість прогонів: {len(self.current_session_results)}
Частинок: {int(self.n_particles.get())}
Розмірність: {int(self.n_dimensions.get())}
Ітерацій: {int(self.max_iterations.get())}
Коефіцієнти: c₁={float(self.c1.get()):.2f}, c₂={float(self.c2.get()):.2f}

{'='*70}
РЕЗУЛЬТАТИ ОСТАННЬОЇ СЕСІЇ
{'='*70}

Найкраще значення: {np.min(current_scores):.6e}
Середнє значення: {np.mean(current_scores):.6e} ± {np.std(current_scores):.6e}
Найгірше значення: {np.max(current_scores):.6e}

Середній час: {np.mean(current_times):.4f} ± {np.std(current_times):.4f} сек
Загальний час: {np.sum(current_times):.4f} сек

{'='*70}
НАЙКРАЩИЙ РОЗВ'ЯЗОК ОСТАННЬОЇ СЕСІЇ
{'='*70}

f(x*) = {np.min(current_scores):.6e}

Координати x*:
"""
        
        for i, val in enumerate(best_pos[:min(10, len(best_pos))], 1):
            stats += f"  x_{i:2d} = {val:+.6e}\n"
        
        if len(best_pos) > 10:
            stats += f"  ... (всього {len(best_pos)} змінних)\n"
        
        # Детальна статистика по кожному прогону останньої сесії
        stats += f"\n{'='*70}\n"
        stats += "ДЕТАЛІ ПО КОЖНОМУ ПРОГОНУ ОСТАННЬОЇ СЕСІЇ\n"
        stats += f"{'='*70}\n\n"
        
        for i, result in enumerate(self.current_session_results, 1):
            stats += f"Прогон {i:2d}: f(x) = {result['best_score']:.6e}, час = {result['time']:.4f} сек\n"
        
        # Статистика за весь час
        if self.all_time_results:
            all_scores = [r['best_score'] for r in self.all_time_results]
            all_times = [r['time'] for r in self.all_time_results]
            
            stats += f"\n{'='*70}\n"
            stats += f"ЗАГАЛЬНА СТАТИСТИКА ЗА ВЕСЬ ЧАС ({len(self.all_time_results)} прогонів)\n"
            stats += f"{'='*70}\n\n"
            stats += f"Найкраще значення: {np.min(all_scores):.6e}\n"
            stats += f"Середнє значення: {np.mean(all_scores):.6e} ± {np.std(all_scores):.6e}\n"
            stats += f"Найгірше значення: {np.max(all_scores):.6e}\n"
            stats += f"Середній час: {np.mean(all_times):.4f} ± {np.std(all_times):.4f} сек\n"
            stats += f"Загальний час: {np.sum(all_times):.4f} сек\n"
        
        self.stats_text.insert("1.0", stats)
        self.stats_text.configure(state="disabled")
    
    def save_results(self):
        """Збереження результатів"""
        if not self.current_session_results:
            self.show_message("Немає результатів для збереження!")
            return
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # Збереження графіків
        self.current_fig.savefig(
            f'/mnt/user-data/outputs/pso_last_session_{timestamp}.png',
            dpi=300,
            bbox_inches='tight'
        )
        
        self.all_runs_fig.savefig(
            f'/mnt/user-data/outputs/pso_all_time_{timestamp}.png',
            dpi=300,
            bbox_inches='tight'
        )
        
        if self.last_pso_with_trajectories and self.last_pso_with_trajectories.trajectories:
            self.trajectory_fig.savefig(
                f'/mnt/user-data/outputs/pso_trajectories_{timestamp}.png',
                dpi=300,
                bbox_inches='tight'
            )
        
        # Збереження статистики
        with open(f'/mnt/user-data/outputs/pso_stats_{timestamp}.txt', 'w', encoding='utf-8') as f:
            f.write(self.stats_text.get("1.0", "end"))
        
        # Повідомлення
        self.show_message(f"Результати збережено!\n\nФайли:\n- pso_last_session_{timestamp}.png\n- pso_all_time_{timestamp}.png\n- pso_trajectories_{timestamp}.png\n- pso_stats_{timestamp}.txt")
    
    def show_message(self, message):
        """Показ повідомлення"""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Повідомлення")
        dialog.geometry("400x200")
        
        label = ctk.CTkLabel(
            dialog,
            text=message,
            font=ctk.CTkFont(size=14),
            wraplength=350
        )
        label.pack(expand=True, pady=20)
        
        button = ctk.CTkButton(
            dialog,
            text="OK",
            command=dialog.destroy,
            width=100
        )
        button.pack(pady=10)


if __name__ == "__main__":
    app = PSOApp()
    app.mainloop()
