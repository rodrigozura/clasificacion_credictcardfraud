"""Safe CLI entry point for final evaluation readiness and evidence checking."""
import argparse
import json
import re
import sys
from pathlib import Path


def main(argv=None, root=None):
    parser = argparse.ArgumentParser(description='Inspect final evaluation readiness or saved evidence.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--preflight', action='store_true', help='Check readiness without executing the evaluation')
    group.add_argument('--check-only', action='store_true', help='Inspect saved evidence without running models')
    group.add_argument('--internal-notebook', help=argparse.SUPPRESS)
    parser.add_argument('--internal-nonce', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    if args.internal_notebook is not None or args.internal_nonce is not None:
        try:
            from project_tools.final_test.runner import run_worker
            run_worker(root, args.internal_notebook, args.internal_nonce)
            return 0
        except Exception as exc:
            message = str(exc)
            for secret in (args.internal_notebook, args.internal_nonce):
                if secret:
                    message = message.replace(secret, '[redacted]')
            message = re.sub(r'(?i)\b[0-9a-f]{32,}\b', '[redacted]', message)
            message = re.sub(r'(?i)\b[A-Z_][A-Z_0-9]*=\S+', '[redacted]', message)
            message = re.sub(r'(?i)\b[A-Z]:[\\/][^\r\n]*', '[path redacted]', message)
            message = re.sub(r"(['\"]).*?\1", '[redacted]', message)
            message = re.sub(r'--\S+(?:\s+\S+)?', '[redacted]', message)
            message = ' '.join(message.split())[:300]
            stage = 'notebook execute' if getattr(exc, 'worker_stage', None) == 'notebook execute' else 'admission or worker setup'
            print(f'Internal worker failed ({stage}): {type(exc).__name__}: {message}', file=sys.stderr)
            return 1
    try:
        if args.preflight:
            from project_tools.final_test.preflight import collect_preflight
            result = collect_preflight(root)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result['ready'] else 1
        if args.check_only:
            from project_tools.final_test.audit import verify_evaluation
            from project_tools.final_test.receipt import ReceiptStore
            audit = verify_evaluation(root)
            receipt = ReceiptStore(root).read()
            print(json.dumps({**audit, 'check_only': True,
                              'receipt_status': receipt.get('status') if receipt else None,
                              'receipt_sealed_by_check': False}, indent=2, allow_nan=False))
            return 0
        from project_tools.final_test.runner import launch, finish, display
        from project_tools.final_test.receipt import ReceiptStore
        from project_tools.final_test.protocol import resolve_protocol
        receipt = ReceiptStore(root).read()
        if receipt is not None:
            if receipt.get('status') != 'completed':
                raise ValueError('Incomplete receipt; human review required')
            protocol = resolve_protocol(root)
            ReceiptStore(root).load_completed(protocol)
            from project_tools.final_test.audit import verify_evaluation
            audit = verify_evaluation(root, receipt['evaluation_id'])
            if audit.get('status') != 'verified' or audit.get('model_count') != 3 or audit.get('run_count') != 3:
                raise ValueError('Saved evaluation audit failed')
            display(audit, sys.stdout)
            return 0
        from project_tools.final_test.preflight import collect_preflight
        ready = collect_preflight(root)
        if not ready['ready'] or ready['mode'] != 'fresh':
            raise ValueError('Fresh evaluation is not ready; human review required')
        return finish(launch(root, resolve_protocol(root), sys.stdout), sys.stdout)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
