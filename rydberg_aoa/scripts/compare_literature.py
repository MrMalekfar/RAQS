"""Compare a completed literature run with a declared spectral or angular reference JSON."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..exceptions import PhysicsConfigurationError
from ..simulation.literature_comparison import compare_reference_data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--benchmark', type=Path, help='Pinned comparison policy for reference schema 3.')
    parser.add_argument('--output', type=Path, help='Separate comparison report JSON.')
    args = parser.parse_args(argv)
    if args.output is not None:
        inputs = {path.resolve() for path in (args.reference, args.benchmark) if path is not None}
        output = args.output.resolve()
        if output.is_relative_to(args.run_directory.resolve()) or output in inputs:
            parser.error('Write the comparison report outside the completed run and input files.')
    try:
        result = compare_reference_data(args.run_directory, args.reference, benchmark_path=args.benchmark)
    except (OSError, ValueError, PhysicsConfigurationError) as exc:
        parser.error(str(exc))
    if args.output is not None:
        temporary = NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.output.parent,
                                       suffix='.tmp', delete=False)
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                json.dump(result, temporary, ensure_ascii=False, allow_nan=False, indent=2)
                temporary.write('\n')
            temporary_path.replace(args.output)
        finally:
            temporary_path.unlink(missing_ok=True)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['comparison']['passes'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
