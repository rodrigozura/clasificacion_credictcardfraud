"""Limited, training-only classical split-Rhat diagnostics for BART."""
import numpy as np


def split_rhat(draws):
    """Return pointwise classical split-Rhat or None when unavailable.

    Input shape is (points, chains, draws), with independent chains along axis 1.
    This is not rank-normalized Rhat or an effective sample size estimate.
    """
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 3 or draws.shape[1] < 2:
        raise ValueError('Expected points, at least two chains, and draws')
    half = draws.shape[2] // 2
    results = []
    for point in draws:
        if half < 2 or not np.isfinite(point).all():
            results.append(None)
            continue
        chains = np.concatenate((point[:, :half], point[:, -half:]), axis=0)
        within = np.mean(np.var(chains, axis=1, ddof=1))
        between = half * np.var(np.mean(chains, axis=1), ddof=1)
        if within <= 0 or not np.isfinite(within + between):
            results.append(None)
            continue
        value = np.sqrt(((half - 1) / half * within + between / half) / within)
        results.append(float(value) if np.isfinite(value) else None)
    return results


def training_monitor(pipeline, x, y):
    """Monitor at most 32 training rows per class, never validation or test."""
    classifier = pipeline.named_steps['classifier']
    model = classifier.model_
    selected = np.concatenate([np.flatnonzero(np.asarray(y) == label)[:32] for label in (0, 1)])
    labels = np.asarray(y)[selected]
    transformed = pipeline.named_steps['scaler'].transform(x.iloc[selected])
    posterior = np.asarray(model.predict(transformed, type='posterior', terms='y_hat', scale='linear'))
    counts = {name: int(getattr(model, name)) for name in
              ('num_gfr', 'num_burnin', 'num_mcmc', 'num_chains', 'keep_every', 'num_samples')}
    chains, samples = counts['num_chains'], counts['num_samples']
    if posterior.shape != (len(selected), samples) or samples % chains:
        raise ValueError('Unexpected BART posterior shape or chain count')
    values = posterior.reshape(len(selected), chains, samples // chains)
    rhats = split_rhat(values)
    finite = [v for v in rhats if v is not None]
    def summary(items):
        return {'min': float(np.min(items)), 'median': float(np.median(items)),
                'max': float(np.max(items))} if items else None
    class_summary = {}
    for label in (0, 1):
        valid = [value for value, actual in zip(rhats, labels) if actual == label and value is not None]
        class_summary[str(label)] = {'rows': int(np.sum(labels == label)), 'rhat': summary(valid)}
    all_finite = bool(np.isfinite(values).all())
    trace_means = np.mean(values, axis=(0, 2)).tolist() if all_finite else None
    trace_spread = np.std(values, axis=(0, 2)).tolist() if all_finite else None
    return {**counts, 'trees': int(model.forest_container_mean.num_trees),
            'threads': classifier.general_params['num_threads'], 'seed': classifier.general_params['random_seed'],
            'monitor_rows': int(len(selected)), 'monitor_class_summary': class_summary,
            'posterior_finite': all_finite, 'rhat': summary(finite),
            'rhat_unavailable_count': len(rhats) - len(finite),
            'chain_means': trace_means, 'chain_spread': trace_spread,
            'warning': len(finite) != len(rhats) or any(value > 1.01 for value in finite),
            'limitation': 'Classical split-Rhat on fixed training rows only; not rank-normalized Rhat, ESS, or proof of convergence.',
            'chain_order': 'consecutive retained draws by chain',
            'probability': 'Phi(mean latent); class 1 when mean latent > 0'}
