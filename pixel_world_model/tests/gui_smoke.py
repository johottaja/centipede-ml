"""Native Tkinter smoke: two tabs, live curves, cancellation, and resume."""
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
import tkinter as tk
from pixel_world_model.config import DEFAULTS, save, load
from pixel_world_model.gui import Launcher
from pixel_world_model.tests.test_pipeline import fixture


def pump(root, launcher, predicate, timeout=60):
    start = time.monotonic()
    ticks = 0
    while time.monotonic() - start < timeout:
        root.update()
        ticks += 1
        if predicate():
            return ticks
        time.sleep(.02)
    raise AssertionError(launcher.log.get('1.0', 'end'))


def main():
    with tempfile.TemporaryDirectory(prefix='centipede-gui-') as temp:
        work = Path(temp)
        fixture(work / 'data')
        settings = work / 'settings.json'
        save(DEFAULTS | dict(dataset=str(work / 'data'), dynamics_output=str(work / 'joint'),
                            dynamics_epochs=1000, dynamics_batch=4, horizon=2,
                            latent_dim=8, hidden_width=16, device='cpu'), settings)
        root = tk.Tk()
        with patch('pixel_world_model.gui.load', lambda: load(settings)), \
             patch('pixel_world_model.gui.save', lambda values: save(values, settings)):
            launcher = Launcher(root)
            root.update()
            assert len(launcher.notebook.tabs()) == 2
            for index, title in enumerate(('Data collection', 'Dynamics training')):
                launcher.notebook.select(index)
                root.update()
                assert launcher.notebook.tab(index, 'text') == title
            launcher.persist()
            assert load(settings)['dynamics_epochs'] == 1000
            launcher.launch('train-dynamics')
            assert launcher.job is not None
            assert all(str(b['state']) == 'disabled' for b, cmd in launcher.buttons if cmd != 'serve-dynamics')
            ticks = pump(root, launcher, lambda: bool(launcher.loss_plot.training))
            launcher.stop()
            ticks += pump(root, launcher, lambda: launcher.job is None)
            assert (work / 'joint' / 'cancelled.pt').exists()
            assert all(str(b['state']) == 'normal' for b, _ in launcher.buttons)
            assert ticks > 10
            launcher.variables['dynamics_epochs'].set('3')
            launcher.variables['dynamics_resume'].set(str(work / 'joint' / 'cancelled.pt'))
            launcher.launch('train-dynamics')
            pump(root, launcher, lambda: launcher.job is None)
            assert (work / 'joint' / 'final.pt').exists(), launcher.log.get('1.0', 'end')
            assert launcher.loss_plot.validation
            assert launcher.loss_plot.canvas.find_all()
            launcher.finish_close()
    print('Native Tkinter smoke passed: two tabs, curves, cancellation, resume, responsive event loop')


if __name__ == '__main__':
    main()
