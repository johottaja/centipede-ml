"""Native Tkinter smoke: three tabs, live JEPA curves, cancellation, and resume."""
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
import tkinter as tk
from jepa.config import DEFAULTS, save, load
from jepa.gui import Launcher
from jepa.runtime import load_checkpoint
from jepa.tests.test_pipeline import fixture


def pump(root, launcher, predicate, timeout=60):
    start = time.monotonic()
    ticks = 0
    while time.monotonic() - start < timeout:
        root.update()
        ticks += 1
        if predicate():
            return ticks
        time.sleep(0.02)
    raise AssertionError(launcher.log.get('1.0', 'end'))


def main():
    with tempfile.TemporaryDirectory(prefix='centipede-gui-') as temp:
        work = Path(temp)
        fixture(work / 'data')
        settings = work / 'settings.json'
        save(
            DEFAULTS | dict(
                dataset=str(work / 'data'),
                dynamics_output=str(work / 'jepa'),
                resolution=64,
                patch_size=16,
                latent_dim=16,
                encoder_depth=1,
                encoder_heads=2,
                hidden_width=16,
                blocks=1,
                spatial_blocks=1,
                predictor_heads=2,
                dynamics_epochs=1000,
                dynamics_batch=4,
                horizon=2,
                data_workers=0,
                device='cpu',
            ),
            settings,
        )
        root = tk.Tk()
        with patch('jepa.gui.load', lambda: load(settings)), \
             patch('jepa.gui.save', lambda values: save(values, settings)):
            launcher = Launcher(root)
            root.update()
            assert len(launcher.notebook.tabs()) == 3
            for index, title in enumerate(('Data collection', 'JEPA training', 'Play / Evaluate')):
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
            assert (work / 'jepa' / 'cancelled.pt').exists()
            assert all(str(b['state']) == 'normal' for b, _ in launcher.buttons)
            assert ticks > 10
            cancelled_epoch = load_checkpoint(work / 'jepa' / 'cancelled.pt', 'dynamics')['epoch']
            launcher.variables['dynamics_epochs'].set(str(cancelled_epoch + 2))
            launcher.variables['dynamics_resume'].set(str(work / 'jepa' / 'cancelled.pt'))
            launcher.launch('train-dynamics')
            pump(root, launcher, lambda: launcher.job is None)
            assert (work / 'jepa' / 'final.pt').exists(), launcher.log.get('1.0', 'end')
            assert launcher.loss_plot.validation
            assert launcher.loss_plot.canvas.find_all()
            launcher.finish_close()
    print('Native Tkinter smoke passed: three tabs, JEPA curves, cancellation, resume, responsive event loop')


if __name__ == '__main__':
    main()
