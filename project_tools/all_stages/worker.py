"""Sequential, non-publishing worker for a manually launched invocation."""
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def _write_proof(path, proof):
    data = json.dumps(proof, sort_keys=True, indent=2, allow_nan=False).encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return hashlib.sha256(data).hexdigest()


def run_worker(root, paths, emit):
    """Run three stages and return audited evidence; never publish success."""
    from . import stages
    from .audit_records import audit_stage_records
    from .fingerprints import capture_sources, verify_sources

    root = Path(root).resolve()
    if paths.full_pipeline_root != (root / 'artifacts/full_pipeline').resolve():
        raise ValueError('Invocation is not owned by the project')
    current = '001'
    try:
        snapshot = capture_sources(root)
        context = stages.load_current_inputs(root)
        context['invocation_source_sha256'] = snapshot
        verify_sources(snapshot)
        results, proofs, rows, seen = [], [], [], set()
        previous = None
        models_verified = 0
        bart_coverage = None
        tracker = None
        for current in ('001', '002', '003'):
            emit({'event': 'stage_started', 'stage': current, 'invocation_id': paths.invocation_id})
            verify_sources(snapshot)
            if current == '001':
                result = stages.run_stage001(root, paths, context)
                tracker = result['tracking']
            elif current == '002':
                result = stages.run_stage002(root, paths, results[0])
            else:
                result = stages.run_stage003(root, paths, results[0], results[1])
            if (result['stage'] != current or result['invocation_id'] != paths.invocation_id
                    or result['context'] is not context or result['tracking'] is not tracker
                    or result['tracking_uri'] != tracker.uri):
                raise ValueError('Stage binding mismatch')
            paths.validate_tracker(tracker)
            batch = paths.validate_batch(current, result['batch_id'], result['batch_dir'])
            displays = result.get('display_config_ids', {})
            runs = result['run_ids']
            if (Path(result['manifest_path']).resolve() != batch / 'manifest.json'
                    or json.loads((batch / 'manifest.json').read_text(encoding='utf-8')) != result['manifest']
                    or result['manifest']['run_ids'] != runs
                    or any(len(run['children']) != 5 for run in runs.values())):
                raise ValueError('Manifest run binding mismatch')
            if current == '002' and displays != {name: name.removesuffix('_001') + '_002' for name in runs}:
                raise ValueError('Invalid display aliases')
            ids = [run_id for run in runs.values() for run_id in [run['parent'], *run['children']]]
            if (len(ids) != {'001': 54, '002': 36, '003': 42}[current]
                    or len(set(ids)) != len(ids) or seen.intersection(ids)
                    or any(not isinstance(i, str) or not re.fullmatch(r'[0-9a-f]{32}', i) for i in ids)):
                raise ValueError('Invalid or overlapping stage runs')
            for name, run in runs.items():
                for run_id in [run['parent'], *run['children']]:
                    tracker.client.set_tag(run_id, 'logical_stage', current)
                    tracker.client.set_tag(run_id, 'pipeline_invocation_id', paths.invocation_id)
                    if current == '002':
                        tracker.client.set_tag(run_id, 'display_alias', displays[name])
            verify_sources(snapshot)
            proof = audit_stage_records(root, paths, result, previous_snapshot=previous)
            verify_sources(snapshot)
            if (proof['stage'] != current or proof['invocation_id'] != paths.invocation_id
                    or proof['batch_id'] != result['batch_id'] or set(proof['run_ids']) != set(ids)
                    or len(proof['rows']) != len(runs)
                    or proof['models_verified'] != len(runs) * 5
                    or set(proof['run_snapshot']['run_ids']) != seen.union(ids)):
                raise ValueError('Stage proof binding mismatch')
            proof_path = batch / 'proof.json'
            proof_sha = _write_proof(proof_path, proof)
            verify_sources(snapshot)
            seen.update(ids)
            previous = proof['run_snapshot']
            if set(previous['run_ids']) != seen:
                raise ValueError('Cumulative tracking proof mismatch')
            results.append(result)
            rows.extend(proof['rows'])
            models_verified += proof['models_verified']
            if current == '001':
                bart_coverage = {'sampled_predictions': proof['bart_sampled_predictions'],
                                 'limit_per_class_per_fold': proof.get('bart_sampling_limit_per_class_per_fold'),
                                 'convergence_verified': proof.get('bart_convergence_verified')}
            proofs.append({'stage': current, 'batch_id': result['batch_id'],
                           'manifest_sha256': proof['manifest_sha256'], 'proof_path': str(proof_path),
                           'proof_sha256': proof_sha, 'row_count': len(proof['rows'])})
            emit({'event': 'stage_completed', 'invocation_id': paths.invocation_id, **proofs[-1]})
        return {'status': 'audited', 'invocation_id': paths.invocation_id, 'private_store_URI': tracker.uri,
                'stages': proofs, 'rows': rows, 'unique_run_ids': len(seen), 'source_snapshot': snapshot,
                'models_verified': models_verified, 'bart_sample_coverage': bart_coverage}
    except Exception as error:
        emit({'event': 'stage_failed', 'stage': current, 'invocation_id': paths.invocation_id,
              'error_type': type(error).__name__})
        raise
