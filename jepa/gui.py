"""Standalone experimental Tkinter launcher for Action-Conditioned JEPA."""
import json
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
from jepa.config import DEFAULTS, PROJECT, SETTINGS, load, save, validate

GROUPS = {
    'Data collection': [
        ('policy_model', 'C51 policy (.zip)', 'file'),
        ('dataset', 'Dataset directory (new for collection)', 'directory'),
        ('collection_workers', 'Collection workers', ''),
        ('episodes', 'Episodes to play', ''),
        ('validation_episodes', 'Held-out episodes', ''),
        ('resolution', 'Image resolution', 'resolution'),
        ('exploration', 'Exploratory C51: random action probability', ''),
        ('random_hold_max', 'Random behavior: maximum action hold (steps)', ''),
        ('seed', 'Seed', ''),
        ('episode_limit', 'Safety cap (transitions per episode)', ''),
    ],
    'JEPA training': [
        ('dataset', 'Dataset directory', 'directory'),
        ('patch_size', 'ViT patch size', ''),
        ('latent_dim', 'Patch embedding dimension', ''),
        ('encoder_depth', 'Encoder ViT layers', ''),
        ('encoder_heads', 'Encoder attention heads', ''),
        ('hidden_width', 'Predictor hidden width', ''),
        ('blocks', 'Dynamics predictor layers', ''),
        ('spatial_blocks', 'Spatial predictor layers', ''),
        ('predictor_heads', 'Predictor attention heads', ''),
        ('horizon', 'Temporal rollout horizon', ''),
        ('mask_ratio', 'Spatial mask ratio', ''),
        ('mask_blocks', 'Spatial mask block count', ''),
        ('spatial_weight', 'Spatial JEPA loss weight', ''),
        ('task_weight', 'Reward/value/survival head weight', ''),
        ('dynamics_lr', 'Learning rate', ''),
        ('dynamics_batch', 'Batch size (at least 2)', ''),
        ('dynamics_epochs', 'Total epochs', ''),
        ('ema_decay', 'EMA decay start', ''),
        ('ema_decay_end', 'EMA decay end', ''),
        ('variance_weight', 'Variance regularization weight', ''),
        ('covariance_weight', 'Covariance regularization weight', ''),
        ('std_target', 'Latent standard deviation target', ''),
        ('seed', 'Seed', ''),
        ('checkpoint_frequency', 'Checkpoint frequency (epochs)', ''),
        ('precision', 'Mixed precision', 'precision'),
        ('compile', 'Compile model (torch.compile)', 'bool'),
        ('data_workers', 'DataLoader workers (0 = main thread)', ''),
        ('shard_cache_size', 'Shard mmap cache size (0 = all)', ''),
        ('preload_dataset', 'Preload uint8 frames into RAM', 'bool'),
        ('dynamics_output', 'Run output directory', 'directory'),
        ('dynamics_resume', 'Resume JEPA checkpoint (optional)', 'file'),
    ],
    'Play / Evaluate': [
        ('play_checkpoint', 'JEPA checkpoint (.pt, blank = auto from run dir)', 'file'),
        ('dynamics_output', 'Fallback run directory', 'directory'),
        ('plan_horizon', 'CEM planning horizon (steps)', ''),
        ('plan_samples', 'CEM candidate sequences', ''),
        ('plan_elites', 'CEM elite count', ''),
        ('plan_iters', 'CEM iterations', ''),
        ('play_episodes', 'Episodes to play', ''),
        ('play_fps', 'Visual playback FPS', ''),
        ('seed', 'Seed', ''),
    ],
}


class LossPlot:
    """Live training and validation objective plot drawn with Tk's native canvas."""
    TRAIN_COLOR = '#2563eb'
    VALIDATION_COLOR = '#d97706'

    def __init__(self, parent, epochs, stage='dynamics'):
        self.window = tk.Toplevel(parent)
        self.window.title('Action-Conditioned JEPA — prediction MSE')
        self.window.geometry('760x440')
        self.window.minsize(540, 330)
        self.epochs = max(int(epochs), 1)
        self.training = []
        self.validation = []
        self.train_loss = None
        self.validation_loss = None

        self.objective = tk.StringVar()
        self._set_objective(stage)
        ttk.Label(self.window, textvariable=self.objective,
                  font=('TkDefaultFont', 13, 'bold')).pack(anchor='w', padx=16, pady=(14, 2))
        self.summary = tk.StringVar(value='Waiting for the first training update…')
        ttk.Label(self.window, textvariable=self.summary).pack(anchor='w', padx=16, pady=(0, 8))

        canvas_bg = self.window.cget('background')
        legend = ttk.Frame(self.window)
        legend.pack(anchor='w', padx=16, pady=(0, 4))
        self._legend_item(legend, 'Training running mean', self.TRAIN_COLOR, canvas_bg, dashed=False)
        self._legend_item(legend, 'Validation', self.VALIDATION_COLOR, canvas_bg, dashed=True)

        self.canvas = tk.Canvas(self.window, height=300, background=canvas_bg,
                                highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill='both', expand=True, padx=12, pady=(0, 12))
        self.canvas.bind('<Configure>', lambda _event: self._redraw())

    @staticmethod
    def _legend_item(parent, label, color, background, dashed):
        sample = tk.Canvas(parent, width=30, height=14, background=background,
                           highlightthickness=0, borderwidth=0)
        sample.pack(side='left', padx=(0, 5))
        options = {'fill': color, 'width': 2}
        if dashed:
            options['dash'] = (5, 3)
        sample.create_line(1, 7, 29, 7, **options)
        ttk.Label(parent, text=label).pack(side='left', padx=(0, 16))

    def is_open(self):
        try:
            return bool(self.window.winfo_exists())
        except tk.TclError:
            return False

    def _set_objective(self, stage='dynamics'):
        self.window.title('Action-Conditioned JEPA — prediction MSE')
        self.objective.set('JEPA autoregressive patch prediction MSE')

    def reset(self, epochs, stage='dynamics'):
        self._set_objective(stage)
        self.epochs = max(int(epochs), 1)
        self.training.clear()
        self.validation.clear()
        self.train_loss = None
        self.validation_loss = None
        self.summary.set('Waiting for the first training update…')
        self.window.deiconify()
        self.window.lift()
        self._redraw()

    def add_training(self, epoch_position, loss):
        self.training.append((float(epoch_position), float(loss)))
        self.train_loss = float(loss)
        self._update_summary(epoch_position)
        self._redraw()

    def add_validation(self, epoch, loss):
        self.validation.append((float(epoch), float(loss)))
        self.validation_loss = float(loss)
        self._update_summary(epoch)
        self._redraw()

    def _update_summary(self, epoch):
        values = [f'Epoch {epoch:.2f} / {self.epochs}']
        if self.train_loss is not None:
            values.append(f'train {self.train_loss:.5g}')
        if self.validation_loss is not None:
            values.append(f'validation {self.validation_loss:.5g}')
        self.summary.set('   ·   '.join(values))

    def _redraw(self):
        if not hasattr(self, 'canvas') or not self.is_open():
            return
        canvas = self.canvas
        canvas.delete('all')
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 180 or height < 150:
            return

        left, right, top, bottom = 66, 18, 14, 42
        plot_width = width - left - right
        plot_height = height - top - bottom
        all_points = self.training + self.validation
        max_loss = max((point[1] for point in all_points), default=1.0)
        y_max = max(max_loss * 1.1, 1e-6)
        x_max = float(self.epochs)

        for tick in range(5):
            fraction = tick / 4
            y = top + plot_height * (1 - fraction)
            value = y_max * fraction
            canvas.create_line(left, y, width - right, y, fill='#d9dee7', width=1)
            canvas.create_text(left - 9, y, text=f'{value:.3g}', anchor='e', fill='#4b5563',
                               font=('TkDefaultFont', 9))
        for tick in range(5):
            value = x_max * tick / 4
            x = left + plot_width * tick / 4
            canvas.create_line(x, top, x, top + plot_height, fill='#edf0f4', width=1)
            canvas.create_text(x, top + plot_height + 8, text=f'{value:g}', anchor='n', fill='#4b5563',
                               font=('TkDefaultFont', 9))
        canvas.create_line(left, top, left, top + plot_height, fill='#6b7280', width=1)
        canvas.create_line(left, top + plot_height, width - right, top + plot_height, fill='#6b7280', width=1)
        canvas.create_text(left, 1, text='MSE', anchor='nw', fill='#374151',
                           font=('TkDefaultFont', 9, 'bold'))
        canvas.create_text(left + plot_width / 2, height - 5, text='Epoch', anchor='s', fill='#374151',
                           font=('TkDefaultFont', 9, 'bold'))

        def coords(points):
            if len(points) > 1200:
                stride = (len(points) - 1) / 1199
                points = [points[round(index * stride)] for index in range(1200)]
            return [coordinate for epoch, loss in points for coordinate in (
                left + plot_width * min(max(epoch / x_max, 0), 1),
                top + plot_height * (1 - min(max(loss / y_max, 0), 1)))]

        train_coords = coords(self.training)
        if len(train_coords) >= 4:
            canvas.create_line(*train_coords, fill=self.TRAIN_COLOR, width=2, smooth=False)
        if len(train_coords) >= 2:
            canvas.create_oval(train_coords[-2] - 3, train_coords[-1] - 3,
                               train_coords[-2] + 3, train_coords[-1] + 3,
                               fill=self.TRAIN_COLOR, outline=self.TRAIN_COLOR)
        val_coords = coords(self.validation)
        if len(val_coords) >= 4:
            canvas.create_line(*val_coords, fill=self.VALIDATION_COLOR, width=2, dash=(5, 3))
        for x, y in zip(val_coords[::2], val_coords[1::2]):
            canvas.create_polygon(x, y - 4, x + 4, y, x, y + 4, x - 4, y,
                                  fill=self.VALIDATION_COLOR, outline=self.VALIDATION_COLOR)


class Launcher:
    def __init__(self, root):
        self.root = root
        root.title('Action-Conditioned JEPA — Centipede')
        root.geometry('920x820')
        root.minsize(720, 620)
        self.events = queue.Queue()
        self.job = None
        self.job_command = None
        self.dashboards = []
        self.loss_plot = None
        values = load()
        self.variables = {
            k: tk.BooleanVar(value=bool(values[k])) if isinstance(DEFAULTS[k], bool) else tk.StringVar(value=str(values[k]))
            for k in DEFAULTS
        }
        self.buttons = []
        self.notebook = None
        self.closing = False

        ttk.Label(
            root,
            text='Collect trajectories → Train Action-Conditioned JEPA → Plan & Play with CEM',
            font=('TkDefaultFont', 14),
        ).pack(anchor='w', padx=16, pady=12)

        notebook = ttk.Notebook(root)
        self.notebook = notebook
        notebook.pack(fill='both', expand=True, padx=12)

        for title, fields in GROUPS.items():
            tab = ttk.Frame(notebook)
            notebook.add(tab, text=title)
            canvas = tk.Canvas(tab, highlightthickness=0)
            scrollbar = ttk.Scrollbar(tab, orient='vertical', command=canvas.yview)
            canvas.configure(yscrollcommand=scrollbar.set)
            scrollbar.pack(side='right', fill='y')
            canvas.pack(fill='both', expand=True)
            form = ttk.Frame(canvas, padding=12)
            window = canvas.create_window((0, 0), window=form, anchor='nw')
            form.bind('<Configure>', lambda e, view=canvas: view.configure(scrollregion=view.bbox('all')))
            canvas.bind('<Configure>', lambda e, view=canvas, win=window: view.itemconfigure(win, width=e.width))

            def wheel(event, view=canvas):
                view.yview_scroll(-int(event.delta) if abs(event.delta) < 120 else -int(event.delta / 120), 'units')

            canvas.bind('<MouseWheel>', wheel)
            form.bind('<MouseWheel>', wheel)
            form.columnconfigure(1, weight=1)
            all_fields = fields + [('device', 'Device', 'device')]
            for row, (key, label, kind) in enumerate(all_fields):
                ttk.Label(form, text=label).grid(row=row, column=0, sticky='w', padx=(0, 12), pady=5)
                if kind in ('resolution', 'device', 'precision'):
                    choices = {
                        'resolution': (64, 84, 128, 192, 256),
                        'device': ('auto', 'cpu', 'mps', 'cuda'),
                        'precision': ('auto', 'bf16', 'fp32'),
                    }[kind]
                    widget = ttk.Combobox(form, textvariable=self.variables[key], values=choices, state='readonly')
                elif kind == 'bool':
                    widget = ttk.Checkbutton(form, variable=self.variables[key])
                else:
                    widget = ttk.Entry(form, textvariable=self.variables[key])
                widget.grid(row=row, column=1, sticky='ew', pady=5)
                widget.bind('<MouseWheel>', wheel)
                if kind in ('file', 'directory'):
                    ttk.Button(form, text='Browse…', command=lambda k=key, d=kind: self.browse(k, d)).grid(
                        row=row, column=2, padx=6
                    )

            bar = ttk.Frame(tab, padding=10)
            bar.pack(fill='x')
            if title == 'Data collection':
                self.button(bar, 'Collect dataset', 'collect')
                ttk.Label(
                    bar,
                    text='Balanced skilled / exploratory / persistent random episodes · Frames, actions & rewards retained',
                    wraplength=600,
                ).pack(side='left', padx=10)
            elif title == 'JEPA training':
                self.button(bar, 'Train JEPA', 'train-dynamics')
                self.button(bar, 'Start live dashboard', 'serve-dynamics')
                ttk.Label(
                    bar,
                    text='ViT patch encoder + 2D masked spatial JEPA + AdaLN action dynamics + reward/value heads',
                    wraplength=420,
                ).pack(side='left', padx=10)
            else:
                self.button(bar, 'Watch JEPA play', 'play')
                self.button(bar, 'Evaluate headless', 'play-headless')
                ttk.Label(
                    bar,
                    text='Latent-space Categorical CEM planning over imagined JEPA rollouts',
                    wraplength=420,
                ).pack(side='left', padx=10)

        bar = ttk.Frame(root, padding=12)
        bar.pack(fill='x')
        ttk.Button(bar, text='Save settings', command=self.persist).pack(side='left')
        self.cancel = ttk.Button(bar, text='Cancel job', command=self.stop, state='disabled')
        self.cancel.pack(side='right')
        self.status = tk.StringVar(value='Ready. Collect a dataset with rewards, train JEPA, then play.')
        ttk.Label(root, textvariable=self.status, wraplength=860).pack(anchor='w', padx=14)
        self.stats = tk.StringVar(value='Device: — | Epoch: — | Updates: — | Validation: —')
        ttk.Label(root, textvariable=self.stats, wraplength=860).pack(anchor='w', padx=14)
        self.progress = ttk.Progressbar(root, maximum=100)
        self.progress.pack(fill='x', padx=14, pady=6)
        self.log = tk.Text(root, height=9, state='disabled', wrap='word')
        self.log.pack(fill='x', padx=14, pady=(0, 12))
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.poll)

    def button(self, bar, label, command):
        button = ttk.Button(bar, text=label, command=lambda: self.launch(command))
        button.pack(side='left', padx=4)
        self.buttons.append((button, command))

    def browse(self, key, kind):
        current = self.variables[key].get().strip()
        path = Path(current).expanduser() if current else PROJECT
        if not path.is_absolute():
            path = PROJECT / path
        if kind == 'file' and current:
            path = path.parent
        while not path.is_dir() and path != path.parent:
            path = path.parent
        options = {'parent': self.root, 'initialdir': str(path)}
        if kind == 'directory':
            value = filedialog.askdirectory(**options)
        else:
            value = filedialog.askopenfilename(
                **options, filetypes=[('Models', '*.pt *.zip'), ('All files', '*')]
            )
        if value:
            self.variables[key].set(value)

    def configuration(self):
        c = {}
        for key, default in DEFAULTS.items():
            try:
                if isinstance(default, bool):
                    c[key] = bool(self.variables[key].get())
                else:
                    c[key] = type(default)(self.variables[key].get())
            except ValueError:
                raise ValueError(f'{key}: enter a valid {type(default).__name__}') from None
        validate(c)
        return c

    def persist(self):
        try:
            c = self.configuration()
            save(c)
            self.status.set(f'Settings saved to {SETTINGS}')
            return c
        except Exception as e:
            self.status.set(str(e))
            messagebox.showerror('Configuration error', str(e), parent=self.root)
            return None

    def launch(self, command):
        c = self.persist()
        if c is None:
            return
        dashboard = command == 'serve-dynamics'
        if self.job is not None and not dashboard:
            return
        cli_command = 'play' if command == 'play-headless' else command
        args = [sys.executable, '-u', '-m', 'jepa.cli', cli_command]
        if command == 'play-headless':
            args.append('--headless')
        for key, value in c.items():
            flag = key.replace('_', '-')
            if isinstance(DEFAULTS[key], bool):
                args.append(f'--{flag}' if value else f'--no-{flag}')
            else:
                args.extend([f'--{flag}', str(value)])
        try:
            proc = subprocess.Popen(
                args, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
            )
        except OSError as exc:
            messagebox.showerror('Cannot launch job', str(exc), parent=self.root)
            return
        if dashboard:
            self.dashboards.append(proc)
        else:
            self.job = proc
            self.job_command = cli_command
            self.progress['value'] = 0
            self.cancel['state'] = 'normal'
            for button, cmd in self.buttons:
                if cmd != 'serve-dynamics':
                    button['state'] = 'disabled'
            if cli_command == 'train-dynamics':
                if self.loss_plot is None or not self.loss_plot.is_open():
                    self.loss_plot = LossPlot(self.root, c['dynamics_epochs'])
                else:
                    self.loss_plot.reset(c['dynamics_epochs'])
        self.status.set(f'Running {command}')
        for stream, structured in ((proc.stdout, True), (proc.stderr, False)):
            threading.Thread(target=self.read, args=(proc, stream, structured), daemon=True).start()

    def read(self, proc, stream, structured):
        for line in stream:
            try:
                event = json.loads(line) if structured else {'type': 'log', 'text': line.rstrip()}
                if not isinstance(event, dict) or 'type' not in event:
                    event = {'type': 'log', 'text': line.rstrip()}
            except json.JSONDecodeError:
                event = {'type': 'log', 'text': line.rstrip()}
            self.events.put((proc, event))
        stream.close()

    def stop(self):
        if self.job and self.job.poll() is None:
            self.job.terminate()
            self.status.set('Cancelling after current update; saving resumable checkpoint…')
            self.cancel['state'] = 'disabled'

    def poll(self):
        while not self.events.empty():
            proc, event = self.events.get()
            if event['type'] == 'history':
                event = event['event']
            if proc == self.job and event['type'] == 'device':
                self.stats.set(f"Device: {event['device']}")
            if proc == self.job and event['type'] == 'validation':
                self.stats.set(
                    f"Epoch: {event['epoch']} | Validation: "
                    + ' | '.join(f'{k}: {v:.5g}' for k, v in event.items() if k not in ('type', 'epoch', 'updates'))
                )
                if (
                    self.job_command == 'train-dynamics'
                    and self.loss_plot is not None
                    and self.loss_plot.is_open()
                    and 'latent_mse' in event
                ):
                    self.loss_plot.add_validation(event['epoch'], event['latent_mse'])
            if proc == self.job and event['type'] == 'episode':
                total_eps = max(int(self.variables['play_episodes'].get() or 1), 1)
                self.progress['value'] = 100 * event['episode'] / total_eps
                self.stats.set(
                    f"Episode {event['episode']}/{total_eps} | Arcade score: {event['arcade_score']} | "
                    f"Segments: {event['segments_destroyed']} | Steps: {event['steps']} | "
                    f"Pred return: {event['avg_expected_return']:.3f}"
                )
            if event['type'] == 'progress' and proc == self.job:
                self.progress['value'] = 100 * event['current'] / max(event['total'], 1)
                if 'epoch' in event:
                    keys = ('latent_mse', 'spatial_mse', 'loss', 'latent_std', 'reward_loss', 'continuation_loss')
                    self.stats.set(
                        f"Epoch: {event['epoch']} | Updates: {event['updates']} | "
                        + ' | '.join(f'{k}: {event[k]:.5g}' for k in keys if k in event)
                    )
                self.status.set(
                    f"{event.get('phase', '')}: {event['current']}/{event['total']} | "
                    f"elapsed {event['elapsed']:.0f}s | ETA {event['eta']:.0f}s | loss {event.get('loss', '—')}"
                )
                if 'played_transitions' in event:
                    self.stats.set(
                        f"Played: {event['played_transitions']} transitions | "
                        f"Stored: {event['stored_transitions']} transitions | Seed: {event['episode_seed']}"
                    )
                if (
                    self.job_command == 'train-dynamics'
                    and self.loss_plot is not None
                    and self.loss_plot.is_open()
                    and event.get('phase') == 'dynamics'
                    and 'epoch_position' in event
                    and 'latent_mse' in event
                ):
                    self.loss_plot.add_training(event['epoch_position'], event['latent_mse'])
            text = json.dumps(event) if event['type'] != 'log' else event['text']
            self.log.configure(state='normal')
            self.log.insert('end', text + '\n')
            if int(self.log.index('end-1c').split('.')[0]) > 500:
                self.log.delete('1.0', '100.0')
            self.log.see('end')
            self.log.configure(state='disabled')
            if event['type'] == 'error':
                self.status.set(event['text'])
            if event['type'] == 'done' and proc == self.job:
                if event.get('cancelled'):
                    self.status.set('Cancelled; see saved dataset/checkpoint in log.')
                elif event.get('phase') == 'play':
                    self.status.set(
                        f"Play complete: {event.get('episodes', 0)} episodes | "
                        f"mean arcade score {event.get('mean_arcade_score', 0):.1f} | "
                        f"mean steps {event.get('mean_steps', 0):.1f}"
                    )
                else:
                    self.status.set('Complete. Review prediction curves, spatial JEPA loss, and held-out baselines.')
        if self.job is not None and self.job.poll() is not None:
            code = self.job.returncode
            self.job = None
            self.cancel['state'] = 'disabled'
            self.job_command = None
            for button, _ in self.buttons:
                button['state'] = 'normal'
            if code:
                self.status.set('Job failed. See the error and diagnostics below.')
        self.dashboards = [p for p in self.dashboards if p.poll() is None]
        self.root.after(100, self.poll)

    def close(self):
        if self.closing:
            return
        self.closing = True
        if self.job is not None:
            self.stop()
            self.status.set('Waiting for checkpoint save before closing…')
            self.root.after(200, self.close_when_done)
        else:
            self.finish_close()

    def close_when_done(self):
        if self.job is not None and self.job.poll() is None:
            self.root.after(200, self.close_when_done)
        else:
            self.finish_close()

    def finish_close(self):
        for proc in self.dashboards:
            if proc.poll() is None:
                proc.terminate()
        self.root.destroy()


def main():
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
