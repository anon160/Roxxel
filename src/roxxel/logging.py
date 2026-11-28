import csv
import os
import sys
import traceback

class Logger:
    """
    A lightweight, asynchronous-friendly Rank-0 Logger for Roxxel.
    
    Provides interactive terminal progress bars via `tqdm` and appends scalar
    metrics to `metrics.csv` when `log_dir` is provided. Coordinates all output
    exclusively on Rank 0 to prevent file contention and terminal clutter in
    distributed JAX/Flax training runs.
    """
    def __init__(self, log_dir: str = None, project: str = None, name: str = None, config: dict = None):
        """
        Args:
            log_dir (str, optional): Directory where `metrics.csv` is written on Rank 0.
            project (str, optional): Kept for backward compatibility.
            name (str, optional): Kept for backward compatibility.
            config (dict, optional): Kept for backward compatibility.
        """
        import jax
        self.is_rank_zero = (jax.process_index() == 0)
        self.pbar = None
        self._log_dir = log_dir
        self._csv_path = os.path.join(log_dir, "metrics.csv") if log_dir else None
        self._csv_file = None
        self._csv_writer = None
        self._csv_fields = None

        if self.is_rank_zero and log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def init_pbar(self, total_steps: int, initial_step: int = 0):
        """
        Lazily initializes the tqdm progress bar on Rank 0 once the 
        total optimization horizon is determined.
        """
        if self.is_rank_zero and self.pbar is None:
            from tqdm.auto import tqdm
            self.pbar = tqdm(total=total_steps, initial=initial_step, desc="Training")

    def update_pbar(self, step: int):
        """Updates the progress bar step count on Rank 0."""
        if self.is_rank_zero and self.pbar is not None:
            self.pbar.update(step - self.pbar.n)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.is_rank_zero:
            if exc_type is not None:
                # Intercept crash tracebacks to log them cleanly to stderr
                print("\n❌ CRITICAL: Uncaught exception occurred during execution!", file=sys.stderr)
                traceback.print_exception(exc_type, exc_val, exc_tb, file=sys.stderr)
            self.close()
        return False

    def log_message(self, message: str, level: int = None):
        """Prints a message to stdout on Rank 0, pushing it safely above the active progress bar."""
        if self.is_rank_zero:
            if self.pbar is not None:
                from tqdm.auto import tqdm
                tqdm.write(message)
            else:
                print(message)

    def _ensure_csv_writer(self, metric_keys):
        if self._csv_writer is not None or not self._csv_path:
            return
        file_exists = os.path.exists(self._csv_path) and os.path.getsize(self._csv_path) > 0
        if file_exists:
            with open(self._csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                self._csv_fields = next(reader, None)
        if not self._csv_fields:
            self._csv_fields = ["step", *metric_keys]
            self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_fields, extrasaction="ignore")
            self._csv_writer.writeheader()
            self._csv_file.flush()
        else:
            self._csv_file = open(self._csv_path, "a", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_fields, extrasaction="ignore")

    def log_metrics_summary(self, step: int, metrics: dict):
        """Updates the progress bar postfix metrics and appends a row to metrics.csv on Rank 0."""
        if self.is_rank_zero:
            if self.pbar is not None:
                self.pbar.update(step - self.pbar.n)
                # Format floating points to avoid float representation clutter in terminal
                formatted_metrics = {
                    k: f"{v:.4f}" if isinstance(v, float) else str(v)
                    for k, v in metrics.items()
                }
                self.pbar.set_postfix(**formatted_metrics)
            if self._csv_path:
                self._ensure_csv_writer(metrics.keys())
                self._csv_writer.writerow({"step": int(step), **metrics})
                self._csv_file.flush()

    def close(self):
        """Cleans up progress bars and flushes/closes CSV log files."""
        if self.is_rank_zero:
            if self._csv_file is not None:
                self._csv_file.flush()
                self._csv_file.close()
                self._csv_file = None
                self._csv_writer = None
            if self.pbar is not None:
                self.pbar.close()
                self.pbar = None
