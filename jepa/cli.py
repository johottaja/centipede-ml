"""CLI for trajectory collection, Action-Conditioned JEPA training, live metrics, and CEM play."""
import argparse
import os
from pathlib import Path
import sys
import traceback
from jepa.config import DEFAULTS, SETTINGS, load, validate
from jepa.runtime import emit


def main(argv=None):
    parser = argparse.ArgumentParser(description='Action-Conditioned JEPA for Centipede')
    parser.add_argument(
        'command',
        choices=('collect', 'train-dynamics', 'train-jepa', 'serve-dynamics', 'play'),
    )
    parser.add_argument('--settings', default=str(SETTINGS))
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--logdir', default=None, help='Run directory or its tensorboard subdirectory')
    parser.add_argument('--headless', action='store_true', help='Run JEPA play without opening a pygame window')
    for key, value in DEFAULTS.items():
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(flag, type=type(value), default=None)
    args = parser.parse_args(argv)
    try:
        c = load(args.settings)
        c.update({key: getattr(args, key) for key in DEFAULTS if getattr(args, key) is not None})
        command = 'train-dynamics' if args.command == 'train-jepa' else args.command
        validate(c, command)
        if command == 'collect':
            from jepa.data import collect
            collect(c)
        elif command == 'train-dynamics':
            from jepa.train import train
            train(c)
        elif command == 'play':
            from jepa.play import play
            play(c, headless=args.headless)
        else:
            command_args = [
                sys.executable, '-m', 'streamlit', 'run',
                str(Path(__file__).with_name('streamlit_inspector.py')),
                '--server.address', args.host, '--server.port', str(args.port),
                '--server.headless', 'true', '--browser.gatherUsageStats', 'false',
                '--', '--output', c['dynamics_output'],
            ]
            if args.logdir:
                command_args.extend(['--logdir', args.logdir])
            os.execv(sys.executable, command_args)
    except Exception as exc:
        emit('error', text=str(exc))
        traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
