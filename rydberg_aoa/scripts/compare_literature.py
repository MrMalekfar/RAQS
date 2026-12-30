"""Compare a completed literature run with a declared spectral or angular reference JSON."""

import argparse
import json
from pathlib import Path

from ..exceptions import PhysicsConfigurationError
from ..simulation.literature_comparison import compare_reference_data
from ..simulation.run_receipt import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--benchmark', type=Path, help='Pinned comparison policy for reference schema 3.')
    parser.add_argument('--output', type=Path, help='Separate comparison report JSON.')
    args = parser.parse_args(argv)
    if args.output is not None:
        inputs = {path.resolve() for path in (args.reference, args.benchmark) if path is not None}
        # write_json also writes a sibling temporary file before replacing the output.
        for path in (args.output, args.output.with_suffix('.tmp')):
            if path.resolve().is_relative_to(args.run_directory.resolve()) or path.resolve() in inputs:
                parser.error('Write the comparison report outside the completed run and input files.')
    try:
        result = compare_reference_data(args.run_directory, args.reference, benchmark_path=args.benchmark)
    except (OSError, ValueError, PhysicsConfigurationError) as exc:
        parser.error(str(exc))
    if args.output is not None:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['comparison']['passes'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
