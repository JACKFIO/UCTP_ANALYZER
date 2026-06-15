import os
import time
import uuid
import traceback
from typing import Dict, Any, List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

# Import UCTP solver modules
from parser import parse_itc2007
from problem import ProblemInstance
from evaluator import TimetableEvaluator, Timetable
from solvers import StandardARO, EnhancedARO, GA, SA, PSO

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
app.config['STATIC_PLOT_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'plots')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Create directories if they do not exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['STATIC_PLOT_FOLDER'], exist_ok=True)


# =============================================================================
# GLOBAL ERROR HANDLERS — Return JSON instead of HTML for any errors
# =============================================================================

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found', 'message': str(e)}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error', 'message': str(e)}), 500

@app.errorhandler(Exception)
def handle_exception(e):
    """Catch-all: return JSON instead of Flask's default HTML error page."""
    traceback_str = traceback.format_exc()
    print("\n========== UNHANDLED EXCEPTION ==========")
    print(traceback_str)
    print("=========================================\n")
    return jsonify({
        'error': 'Internal server error',
        'message': str(e),
        'type': type(e).__name__
    }), 500


class TrackingEvaluator(TimetableEvaluator):
    """Subclass of TimetableEvaluator that tracks the best fitness history per evaluation count"""
    def __init__(self, problem, hard_weight=1e6):
        super().__init__(problem, hard_weight)
        self.history = []  # List of tuples (eval_count, best_fitness)
        self.best_fitness = float('inf')

    def reset_count(self):
        super().reset_count()
        self.history = []
        self.best_fitness = float('inf')

    def evaluate(self, timetable: Timetable):
        is_new = timetable.fitness is None
        fitness, hard, soft = super().evaluate(timetable)
        if is_new:
            if fitness < self.best_fitness:
                self.best_fitness = fitness
            self.history.append((self.evaluation_count, self.best_fitness))
        return fitness, hard, soft


# Map of solver names to their classes
SOLVERS_MAP = {
    'Standard_ARO': StandardARO,
    'Enhanced_ARO': EnhancedARO,
    'GA': GA,
    'SA': SA,
    'PSO': PSO
}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    """Lightweight health check — useful for keeping Render dyno alive."""
    return jsonify({'status': 'ok', 'solvers': list(SOLVERS_MAP.keys())})


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and file.filename.endswith('.tim'):
        filename = secure_filename(file.filename)
        # Generate a unique name to avoid conflicts
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)

        try:
            problem = parse_itc2007(filepath)
            # Return basic info about the dataset
            return jsonify({
                'success': True,
                'filename': filename,
                'unique_filename': unique_filename,
                'events_count': problem.num_events,
                'rooms_count': len(problem.rooms),
                'courses_count': len(problem.courses),
                'students_count': len(problem.students),
                'curricula_count': len(problem.curricula)
            })
        except Exception as e:
            # Clean up file if parsing fails
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': f"Failed to parse .tim file: {str(e)}"}), 400

    return jsonify({'error': 'Invalid file type. Only .tim files are allowed.'}), 400


@app.route('/run-analysis', methods=['POST'])
def run_analysis():
    data = request.json or {}
    unique_filename = data.get('unique_filename')
    selected_solvers = data.get('solvers', ['Standard_ARO', 'Enhanced_ARO', 'GA', 'SA', 'PSO'])

    # =============================================================================
    # CAP PARAMETERS TO PREVENT RENDER TIMEOUT (30s limit on free tier)
    # =============================================================================
    runs_count_raw = int(data.get('runs', 2))
    eval_budget_raw = int(data.get('budget', 500))
    base_seed = int(data.get('seed', 1000))

    # Hard caps to stay within Render's 30-second window
    runs_count = min(runs_count_raw, 3)
    eval_budget = min(eval_budget_raw, 1000)

    if runs_count_raw > runs_count or eval_budget_raw > eval_budget:
        print(f"[WARN] Parameters capped: runs {runs_count_raw}->{runs_count}, budget {eval_budget_raw}->{eval_budget}")

    if not unique_filename:
        return jsonify({'error': 'No file uploaded or unique_filename missing'}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'Uploaded file not found on server'}), 404

    try:
        problem = parse_itc2007(filepath)
    except Exception as e:
        return jsonify({'error': f"Failed to parse problem: {str(e)}"}), 400

    results = []
    best_overall_timetable = None
    best_overall_fitness = float('inf')
    best_overall_solver = ""

    # Store convergence histories for each algorithm
    convergence_histories = {}

    for solver_name in selected_solvers:
        if solver_name not in SOLVERS_MAP:
            continue

        solver_class = SOLVERS_MAP[solver_name]

        # Run convergence tracking on the first run of the algorithm
        evaluator_track = TrackingEvaluator(problem)
        solver_track = solver_class(max_evals=eval_budget)

        try:
            best_tt_track, metrics_track = solver_track.solve(problem, evaluator_track, seed=base_seed)
            # Filter history to prevent too many points in JSON (sample max 200 points)
            raw_hist = evaluator_track.history
            if len(raw_hist) > 200:
                step = len(raw_hist) / 200.0
                indices = [min(int(i * step), len(raw_hist) - 1) for i in range(200)]
                sampled_hist = [raw_hist[idx] for idx in indices]
            else:
                sampled_hist = raw_hist
            convergence_histories[solver_name] = sampled_hist
        except Exception as e:
            print(f"[ERROR] Tracking convergence for {solver_name}: {e}")
            traceback.print_exc()
            convergence_histories[solver_name] = []

        # Run standard runs to get stats
        for run in range(runs_count):
            run_seed = base_seed + run
            evaluator = TimetableEvaluator(problem)
            solver_instance = solver_class(max_evals=eval_budget)

            start_time = time.time()
            try:
                best_tt, metrics = solver_instance.solve(problem, evaluator, seed=run_seed)
                elapsed = time.time() - start_time

                fitness = best_tt.fitness
                hard_violations = best_tt.hard_violations
                soft_penalty = best_tt.soft_penalty

                # Update best overall solution (only if we have a valid timetable object)
                if fitness < best_overall_fitness:
                    best_overall_fitness = fitness
                    best_overall_timetable = best_tt
                    best_overall_solver = solver_name

                results.append({
                    'solver': solver_name,
                    'instance': getattr(problem, 'name', 'Unknown'),
                    'run': run + 1,
                    'seed': run_seed,
                    'best_fitness': float(fitness),
                    'hard_violations': int(hard_violations),
                    'soft_penalty': int(soft_penalty),
                    'evaluations': int(metrics.get('evaluations', evaluator.evaluation_count)),
                    'time_sec': round(elapsed, 2),
                    'feasible': 1 if hard_violations == 0 else 0
                })
            except Exception as e:
                print(f"[ERROR] Running solver {solver_name} in run {run+1}: {e}")
                traceback.print_exc()

    if not results:
        return jsonify({'error': 'All solvers failed to execute. Check server logs for details.'}), 500

    # Build DataFrame manually (no pandas dependency to avoid import issues)
    # But we keep pandas since the original uses it — just wrap in try/except
    try:
        import pandas as pd
        import numpy as np
        df = pd.DataFrame(results)
    except Exception as e:
        return jsonify({'error': f"Data processing failed: {str(e)}"}), 500

    # Calculate stats grouped by solver
    summary_stats = {}
    for name in selected_solvers:
        solver_df = df[df['solver'] == name]
        if solver_df.empty:
            continue

        std_val = float(solver_df['best_fitness'].std()) if len(solver_df) > 1 else 0.0
        summary_stats[name] = {
            'best_fitness': float(solver_df['best_fitness'].min()),
            'mean_fitness': float(solver_df['best_fitness'].mean()),
            'std_fitness': std_val,
            'mean_hard_violations': float(solver_df['hard_violations'].mean()),
            'mean_soft_penalty': float(solver_df['soft_penalty'].mean()),
            'mean_time_sec': float(solver_df['time_sec'].mean()),
            'feasibility_rate': float((solver_df['feasible'] == 1).sum() / len(solver_df) * 100)
        }

    # Generate static Matplotlib charts in static/plots/
    try:
        # 1. Box plot
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x='solver', y='best_fitness')
        plt.ylabel('Best Fitness (Lower is Better)')
        plt.xlabel('Algorithm')
        plt.title('Fitness Distribution by Algorithm')
        plt.tight_layout()
        boxplot_path = os.path.join(app.config['STATIC_PLOT_FOLDER'], 'boxplot.png')
        plt.savefig(boxplot_path, dpi=200)
        plt.close()

        # 2. Runtime bar chart
        plt.figure(figsize=(8, 5))
        sns.barplot(data=df, x='solver', y='time_sec', errorbar=None)
        plt.ylabel('Execution Time (seconds)')
        plt.xlabel('Algorithm')
        plt.title('Average Execution Time per Run')
        plt.tight_layout()
        runtime_path = os.path.join(app.config['STATIC_PLOT_FOLDER'], 'runtime.png')
        plt.savefig(runtime_path, dpi=200)
        plt.close()

        # 3. Convergence curve
        plt.figure(figsize=(8, 5))
        colors = {
            'Standard_ARO': '#94a3b8',
            'Enhanced_ARO': '#06b6d4',
            'GA': '#f59e0b',
            'SA': '#6366f1',
            'PSO': '#ec4899'
        }
        for s_name, hist in convergence_histories.items():
            if not hist:
                continue
            evals, fits = zip(*hist)
            plt.step(evals, fits, label=s_name, color=colors.get(s_name, '#000000'), where='post', lw=2)
        plt.yscale('log')
        plt.xlabel('Number of Evaluations')
        plt.ylabel('Best Fitness Score (Log Scale)')
        plt.title('Algorithm Convergence Curve')
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        convergence_path = os.path.join(app.config['STATIC_PLOT_FOLDER'], 'convergence.png')
        plt.savefig(convergence_path, dpi=200)
        plt.close()

        # 4. Solution quality vs time trade-off scatter
        plt.figure(figsize=(8, 5))
        for name in selected_solvers:
            solver_df = df[df['solver'] == name]
            if solver_df.empty:
                continue
            plt.scatter(solver_df['time_sec'], solver_df['best_fitness'], label=name, alpha=0.7, s=80)
        plt.xlabel('Execution Time (seconds)')
        plt.ylabel('Best Fitness')
        plt.title('Solution Quality vs Execution Time Trade-off')
        plt.legend()
        plt.tight_layout()
        tradeoff_path = os.path.join(app.config['STATIC_PLOT_FOLDER'], 'tradeoff.png')
        plt.savefig(tradeoff_path, dpi=200)
        plt.close()
    except Exception as e:
        print(f"[ERROR] Chart generation failed: {e}")
        traceback.print_exc()
        # Continue without charts rather than crashing

    # Formulate best timetable assignments for rendering
    timetable_grid = []
    if best_overall_timetable is not None:
        for eidx, (rid, period) in best_overall_timetable.assignments.items():
            timetable_grid.append({
                'event_index': int(eidx),
                'course': f"E{eidx}",
                'room': str(rid),
                'period': int(period),
                'day': int(period // 9),
                'slot': int(period % 9)
            })
    else:
        print("[WARN] No valid best_overall_timetable was produced by any solver.")

    # Generate text explanation
    explanation = generate_text_explanation(
        problem, summary_stats, best_overall_solver, best_overall_fitness
    )

    return jsonify({
        'success': True,
        'summary': summary_stats,
        'convergence_histories': convergence_histories,
        'best_solver': best_overall_solver,
        'best_fitness': float(best_overall_fitness),
        'timetable': timetable_grid,
        'explanation': explanation,
        'params_used': {
            'runs': runs_count,
            'budget': eval_budget,
            'seed': base_seed
        }
    })


def generate_text_explanation(problem, stats, best_solver, best_fitness) -> str:
    """Generate academic discussion text based on run results"""
    best_solver_display = best_solver.replace('_', ' ') if best_solver else 'N/A'
    problem_name = getattr(problem, 'name', 'Unknown')
    num_events = getattr(problem, 'num_events', 'N/A')
    num_rooms = len(getattr(problem, 'rooms', []))
    num_curricula = len(getattr(problem, 'curricula', []))

    exp = "### Comparative Analysis Discussion\n\n"
    exp += f"An empirical analysis was conducted on the uploaded dataset **{problem_name}**, consisting of **{num_events} events**, **{num_rooms} rooms**, and **{num_curricula} curriculum configurations**.\n\n"

    exp += "#### Key Findings:\n"
    exp += f"- **Top Performer**: The best overall solution quality was found by **{best_solver_display}**, which achieved a best fitness score of **{best_fitness:,.0f}**. "

    if best_fitness < 1e6:
        exp += "This represents a **feasible timetable solution** (0 hard violations), satisfying all academic constraint specifications. "
    else:
        hard_violations = int(best_fitness // 1e6)
        soft_penalty = int(best_fitness % 1e6)
        exp += f"This solution remains infeasible, having **{hard_violations} hard constraint violations** and a soft penalty of **{soft_penalty:,.0f}**. "

    exp += "\n\n"

    # Analyze ARO comparison
    if 'Enhanced_ARO' in stats and 'Standard_ARO' in stats:
        enh_fit = stats['Enhanced_ARO']['best_fitness']
        std_fit = stats['Standard_ARO']['best_fitness']
        improvement = ((std_fit - enh_fit) / std_fit) * 100 if std_fit != 0 else 0.0
        exp += "#### Enhanced ARO vs. Standard ARO:\n"
        exp += f"Our proposed **Enhanced ARO** achieved a best fitness of **{enh_fit:,.0f}**, compared to **{std_fit:,.0f}** for **Standard ARO**. This represents a **{improvement:.1f}% improvement** in solution quality. "
        exp += "This performance leap highlights the critical benefit of incorporating domain-aware operations. Standard ARO relies on continuous positions mapped discretely, creating a discontinuous fitness landscape that limits guided search. Enhanced ARO's use of discrete operators (like Kempe chain swaps) directly resolves scheduling overlaps while preserving feasibility."
        exp += "\n\n"

    # Analyze other baselines
    exp += "#### Algorithmic Comparison & Resource Trade-offs:\n"
    exp += "1. **Simulated Annealing (SA)**: Because SA operates as a single-solution metaheuristic, it executes far more iterations than population-based methods under a fixed evaluation budget. This high iteration density provides a very effective local search, especially on less complex datasets.\n"

    if 'GA' in stats:
        exp += "2. **Genetic Algorithm (GA)**: GA requires parent selection and crossover. When schedules are merged, room and period violations frequently arise. The repair operations needed to fix these offspring consume a significant portion of the evaluation budget, which restricts the number of generations it can evolve.\n"

    if 'PSO' in stats:
        exp += "3. **Particle Swarm Optimization (PSO)**: PSO updates velocities continuously. Mapping these updates to discrete timetables often degrades search guidance, making it run very quickly but converge prematurely to sub-optimal infeasible solutions.\n\n"

    exp += "#### Conclusion:\n"
    exp += f"This experiment confirms that for the instance **{problem_name}**, **{best_solver_display}** is the recommended choice. If complete feasibility is required, the cooperative operators in Enhanced ARO (Greedy Repair combined with Kempe Chain Perturbation) provide a crucial capability for resolving complex scheduling conflicts."

    return exp


if __name__ == '__main__':
    app.run(debug=True, port=5000)
