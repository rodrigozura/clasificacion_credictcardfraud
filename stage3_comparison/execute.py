"""Read-only checks and guarded execution of the Stage 3 batch."""
import argparse
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3
MAX_RSS = 10 * GIB
MIN_MEMORY = 3 * GIB
MIN_DISK = 20 * GIB
TIMEOUT = 7200


def resources(root):
    return {'available_memory_bytes': psutil.virtual_memory().available,
            'free_disk_bytes': psutil.disk_usage(str(root)).free}


def preflight(root=ROOT, expected_baseline=260):
    """Validate existing production inputs without creating a tracking client."""
    from stage3_comparison.inputs import load_stage3_inputs
    from rf_xgb_adjustments.training import FEATURES
    from stage3_comparison.production import capture_run_snapshot
    from stage3_comparison.registry import DECLARATIONS, resolve_configurations

    root = Path(root).resolve()
    current = resources(root)
    bundle = load_stage3_inputs(root)
    configs = resolve_configurations(root)
    if set(configs) != set(DECLARATIONS):
        raise ValueError('Expected seven fixed configurations')
    database = root / 'artifacts/training/mlflow/mlflow.db'
    snapshot = capture_run_snapshot(database)
    if expected_baseline is not None and len(snapshot['run_ids']) != expected_baseline:
        raise ValueError('Unexpected historical run count')
    return {'status': 'ready', 'resources': current,
            'resources_ok': current['available_memory_bytes'] >= MIN_MEMORY and current['free_disk_bytes'] >= MIN_DISK,
            'limits': {'owned_rss_bytes': MAX_RSS, 'available_memory_bytes': MIN_MEMORY,
                       'free_disk_bytes': MIN_DISK, 'runtime_seconds': TIMEOUT},
            'tracking_database': str(database), 'tracking_uri': 'sqlite:///' + database.as_posix(),
            'baseline_runs': len(snapshot['run_ids']), 'input_rows': len(bundle['data']),
            'features': list(FEATURES),
            'partitions': {str(k): int(v) for k, v in bundle['indices'].partition.value_counts().items()},
            'folds': {str(k): int(v) for k, v in bundle['indices'].loc[
                bundle['indices'].partition == 'development', 'validation_fold'].value_counts().items()},
            'configurations': configs, 'source_batch_id': bundle['source_batch_id'],
            'provenance': bundle['provenance'], 'fingerprints': bundle['source_snapshot'],
            'versions': bundle['versions'], 'expected_new_runs': 42, 'expected_models': 35}


def check_only(batch_id=None):
    from stage3_comparison.audit import audit_saved_results
    return audit_saved_results(ROOT, batch_id)


def stop_owned(owned):
    for process in reversed(owned):
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(owned, timeout=5)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass


def worker(result_path):
    from stage3_comparison.production import run_stage3, _hash_file, _write_json
    result = run_stage3(ROOT, publish=False)
    manifest = ROOT / 'artifacts/stage3_comparison/batches' / result['batch_id'] / 'manifest.json'
    _write_json(result_path, {'batch_id': result['batch_id'], 'manifest_sha256': _hash_file(manifest)})
    summary = {name: {key: value for key, value in item['summary'].items()
                      if key in ('cv_accuracy_mean', 'cv_precision_mean', 'cv_recall_mean', 'cv_f1_mean')}
               for name, item in result['results'].items()}
    print(json.dumps({'summary': summary, 'fold_models': 35, 'runs': 42}, indent=2), flush=True)


def guarded():
    check = preflight()
    if not check['resources_ok']:
        raise ValueError('Insufficient available memory or free disk before launch')
    directory = ROOT / 'artifacts/stage3_comparison/guards' / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    peak = 0
    minimum_memory = check['resources']['available_memory_bytes']
    minimum_disk = check['resources']['free_disk_bytes']
    reason = None
    seen = set()
    process = None
    stop_attempted = False
    try:
        with (directory / 'stdout.log').open('w', encoding='utf-8') as stream:
            process = subprocess.Popen([sys.executable, '-m', 'stage3_comparison.execute', '--result-path', str(directory / 'result.json'), '--worker'],
                                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            seen.add(process.pid)
            try:
                owner = psutil.Process(process.pid)
                while process.poll() is None:
                    try:
                        owned = [owner, *owner.children(recursive=True)]
                        seen.update(p.pid for p in owned)
                        rss = 0
                        for p in owned:
                            try:
                                rss += p.memory_info().rss
                            except psutil.NoSuchProcess:
                                pass
                        peak = max(peak, rss)
                        current = resources(ROOT)
                        minimum_memory = min(minimum_memory, current['available_memory_bytes'])
                        minimum_disk = min(minimum_disk, current['free_disk_bytes'])
                        if rss > MAX_RSS:
                            reason = 'owned RSS exceeds 10 GiB'
                        elif current['available_memory_bytes'] < MIN_MEMORY:
                            reason = 'system available memory below 3 GiB'
                        elif current['free_disk_bytes'] < MIN_DISK:
                            reason = 'free disk below 20 GiB'
                        elif time.monotonic() - started > TIMEOUT:
                            reason = 'wall time exceeds 7200 seconds'
                        if reason:
                            if process.poll() is None:
                                stop_attempted = True
                                stop_owned(owned)
                                process.wait()
                            break
                    except psutil.NoSuchProcess:
                        if process.poll() is None:
                            reason = 'owned process disappeared from monitoring'
                            process.terminate()
                            process.wait()
                            break
                    time.sleep(1)
            except psutil.NoSuchProcess:
                if process.poll() is None:
                    reason = 'owned process disappeared from monitoring'
                    process.terminate()
                    process.wait()
            except Exception as exc:
                reason = reason or f'guard error: {exc}'
                if process.poll() is None and not stop_attempted:
                    try:
                        stop_attempted = True
                        stop_owned([owner, *owner.children(recursive=True)])
                    except Exception as cleanup:
                        reason += f'; cleanup incomplete: {cleanup}'
                        process.terminate()
                    process.wait()
                elif stop_attempted:
                    reason += '; cleanup incomplete'
                raise
            if not reason and process.returncode == 0:
                from stage3_comparison.production import publish_validated_batch
                def check_final_resources():
                    current = resources(ROOT)
                    if current['available_memory_bytes'] < MIN_MEMORY or current['free_disk_bytes'] < MIN_DISK:
                        raise ValueError('Insufficient resources at publication')
                    if time.monotonic() - started > TIMEOUT:
                        raise ValueError('Wall time exceeded at publication')
                try:
                    publish_validated_batch(ROOT, directory / 'result.json', check_final_resources)
                except Exception as exc:
                    reason = f'publication refused: {exc}'
    finally:
        record = {'root_pid': process.pid if process else None, 'owned_pids_observed': sorted(seen),
                  'exit': process.returncode if process else None, 'reason': reason,
                  'peak_rss_bytes': peak, 'min_available_memory_bytes': minimum_memory,
                  'min_free_disk_bytes': minimum_disk, 'duration_seconds': time.monotonic() - started}
        (directory / 'guard.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print((directory / 'stdout.log').read_text(encoding='utf-8', errors='replace'))
    print(json.dumps(record, indent=2))
    if reason or process.returncode:
        raise SystemExit(process.returncode or 1)


def main(argv=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--batch-id')
    parser.add_argument('--result-path', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.batch_id and not args.check_only:
        parser.error('--batch-id requires --check-only')
    if args.check_only:
        print(json.dumps(check_only(args.batch_id), indent=2))
    elif args.preflight_only:
        try:
            result = preflight()
        except Exception as exc:
            print(json.dumps({'status': 'blocked', 'error_type': type(exc).__name__, 'error': str(exc)}, indent=2))
            raise SystemExit(1) from exc
        print(json.dumps(result, indent=2))
        if not result['resources_ok']:
            raise SystemExit(1)
    elif args.worker:
        if not args.result_path:
            parser.error('--worker requires --result-path')
        worker(args.result_path)
    else:
        guarded()


if __name__ == '__main__':
    main()
