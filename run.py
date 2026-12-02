"""Select the M37 or S53 recipe and run the requested entry point."""

import argparse
import importlib
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('M37', 'S53'), type=str.upper)
    parser.add_argument('entry', choices=('hrl', 'igat', 'cache'))
    parser.add_argument('args', nargs=argparse.REMAINDER, help='Arguments for the selected entry point')
    options = parser.parse_args()

    # The shared modules import the selected recipe through the original module names.
    sys.modules['para'] = importlib.import_module(f'para_{options.variant}')
    if options.entry == 'hrl':
        sys.modules['RL_brain_dqn'] = importlib.import_module(f'RL_brain_dqn_{options.variant}')
        sys.argv = [f'HRL_{options.variant}.py', *options.args]
        importlib.import_module(f'HRL_{options.variant}').main()
    else:
        filename = 'IGAT-Train.py' if options.entry == 'igat' else 'data_utils.py'
        sys.argv = [filename, *options.args]
        runpy.run_path(str(Path(__file__).resolve().with_name(filename)), run_name='__main__')


if __name__ == '__main__':
    main()
