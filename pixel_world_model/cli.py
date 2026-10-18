"""Collection, joint training, and remote live metrics."""
import argparse
from pathlib import Path
import os
import sys
import traceback
from pixel_world_model.config import DEFAULTS, SETTINGS, load, validate
from pixel_world_model.runtime import emit


def main(argv=None):
    parser = argparse.ArgumentParser(description='Joint latent world model experiment')
    parser.add_argument('command', choices=('collect', 'train-dynamics', 'serve-dynamics'))
    parser.add_argument('--settings', default=str(SETTINGS))
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--logdir', default=None, help='Run directory or its tensorboard subdirectory')
    for key, value in DEFAULTS.items():
        parser.add_argument('--' + key.replace('_', '-'), type=type(value), default=None)
    args = parser.parse_args(argv)
    try:
        c = load(args.settings)
        c.update({key: getattr(args, key) for key in DEFAULTS if getattr(args, key) is not None})
        validate(c, args.command)
        if args.command == 'collect':
            from pixel_world_model.data import collect
            collect(c)
        elif args.command == 'train-dynamics':
            from pixel_world_model.train import train
            train(c)
        else:
            command = [sys.executable, '-m', 'streamlit', 'run',
                       str(Path(__file__).with_name('streamlit_inspector.py')),
                       '--server.address', args.host, '--server.port', str(args.port),
                       '--server.headless', 'true', '--browser.gatherUsageStats', 'false', '--', '--output', c['dynamics_output']]
            if args.logdir:
                command.extend(['--logdir', args.logdir])
            os.execv(sys.executable, command)
    except Exception as exc:
        emit('error', text=str(exc))
        traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
