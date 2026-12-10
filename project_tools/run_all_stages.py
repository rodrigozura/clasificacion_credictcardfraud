"""Entry point for the supervised three-stage classifier pipeline."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import uuid


ROOT = Path(__file__).resolve().parent.parent


def _internal_worker(invocation_id, nonce):
    from .all_stages.contracts import InvocationPaths

    try:
        root = ROOT.resolve()
        paths = InvocationPaths(root / 'artifacts/full_pipeline', invocation_id)
        if not isinstance(nonce, str) or not re.fullmatch(r'[0-9a-f]{64}', nonce):
            raise ValueError('Invalid worker binding')
        with (paths.root / 'owner.json').open(encoding='utf-8') as file:
            owner = json.load(file)
        if (not isinstance(owner, dict) or owner.get('root') != str(root)
                or owner.get('invocation_id') != invocation_id
                or type(owner.get('parent_pid')) is not int or owner['parent_pid'] != os.getppid()
                or not isinstance(owner.get('nonce'), str)
                or not secrets.compare_digest(owner['nonce'], nonce)):
            raise ValueError('Invalid worker binding')

        from .all_stages.worker import run_worker

        def emit(event):
            if not isinstance(event, dict) or event.get('invocation_id') != invocation_id:
                raise ValueError('Invalid worker event binding')
            print('ALL_STAGES_EVENT ' + json.dumps(event, allow_nan=False), flush=True)

        result = run_worker(root, paths, emit)
        if (not isinstance(result, dict) or result.get('status') != 'audited'
                or result.get('invocation_id') != invocation_id or 'nonce' in result):
            raise ValueError('Invalid audited worker result')
        result['nonce'] = nonce
        data = json.dumps(result, sort_keys=True, indent=2, allow_nan=False).encode('utf-8')
        destination = paths.root / 'worker_result.json'
        temporary = paths.root / f'.worker_result.{uuid.uuid4().hex}.tmp'
        try:
            with temporary.open('xb') as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return 0
    except Exception:
        print('Internal worker failed or has an invalid binding.', file=sys.stderr, flush=True)
        return 1


def _positive_hours(value):
    try:
        hours = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('must be a positive finite number') from error
    if not math.isfinite(hours) or hours <= 0:
        raise argparse.ArgumentTypeError('must be a positive finite number')
    return hours


def main(argv=None):
    parser = argparse.ArgumentParser(description='Check readiness for the three-stage classifier pipeline.')
    parser.add_argument('--preflight', action='store_true', help='report the plan and resource checks without starting training')
    parser.add_argument('--timeout-hours', type=_positive_hours, default=4, help='per-stage timeout in hours (default: 4)')
    parser.add_argument('--internal-worker', help=argparse.SUPPRESS)
    parser.add_argument('--internal-nonce', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.internal_worker is not None or args.internal_nonce is not None:
        if args.preflight or args.internal_worker is None or args.internal_nonce is None:
            return 1
        return _internal_worker(args.internal_worker, args.internal_nonce)
    from .all_stages.preflight import collect_preflight

    report = collect_preflight(ROOT, args.timeout_hours)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.preflight or not report['ready']:
        return 0 if report['ready'] else 1
    from .all_stages.publish import finalize_run
    from .all_stages.coordinator import run_supervised
    return finalize_run(run_supervised(ROOT, args.timeout_hours))


if __name__ == '__main__':
    raise SystemExit(main())
