"""Compare directional protein ipSAE from AF3 confidence JSON files."""

import argparse
import json
import math
from pathlib import Path


DEFAULT_CUTOFF = 10.0
DEFAULT_ATOL = 1e-4


def _direction(pae, rows, columns, cutoff):
    best = 0.0
    for i in rows:
        errors = []
        for j in columns:
            error = pae[i][j]
            if type(error) not in (int, float) or not math.isfinite(error) or error < 0:
                raise ValueError(f'PAE at row {i}, column {j} must be finite and nonnegative')
            if error < cutoff:
                errors.append(error)
        if errors:
            count = len(errors)
            d0 = max(1.0, 1.24 * (max(count, 26) - 15) ** (1.0 / 3.0) - 1.8)
            score = math.fsum(1.0 / (1.0 + (error / d0) ** 2) for error in errors) / count
            best = max(best, score)
    return best


def protein_ipsae(pae, token_chain_ids, chains, cutoff=DEFAULT_CUTOFF):
    """Return the best anchored score in each direction for two protein chains.

    Each chain has one token per residue. For each anchor residue, the partner
    count below the PAE cutoff sets its distance scale. See Dunbrack et al.,
    https://doi.org/10.1101/2025.02.10.637595, and the per-residue calculation
    in https://github.com/DunbrackLab/IPSAE.
    """
    first, second = chains
    if not first or not second or first == second:
        raise ValueError('Choose two distinct chain IDs')
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('The PAE cutoff must be finite and positive')
    if not isinstance(token_chain_ids, (list, tuple)) or any(
        not isinstance(chain, str) or not chain for chain in token_chain_ids
    ):
        raise ValueError('Expected a list of token chain IDs')
    n = len(token_chain_ids)
    if not isinstance(pae, (list, tuple)) or len(pae) != n or any(
        not isinstance(row, (list, tuple)) or len(row) != n for row in pae
    ):
        raise ValueError('Expected a square PAE matrix with one row per token chain ID')
    indices_a = [i for i, chain in enumerate(token_chain_ids) if chain == first]
    indices_b = [i for i, chain in enumerate(token_chain_ids) if chain == second]
    if not indices_a or not indices_b:
        raise ValueError(f'Both chains {first!r} and {second!r} must occur in the confidence file')
    return _direction(pae, indices_a, indices_b, cutoff), _direction(pae, indices_b, indices_a, cutoff)


def read_scores(path, chains, cutoff):
    try:
        with path.open() as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ValueError('Expected an AF3 confidence object')
        chain_ids = data.get('token_chain_ids')
        scores = protein_ipsae(data.get('pae'), chain_ids, chains, cutoff)
    except (OSError, ValueError) as error:
        raise ValueError(f'{path}: {error}') from error
    return scores, tuple(chain_ids.count(chain) for chain in chains)


def matching_files(reference, candidate):
    if reference.is_file() and candidate.is_file():
        return [(reference, candidate)]
    if not reference.is_dir() or not candidate.is_dir():
        raise ValueError('Supply two confidence files or two directories')
    references = {
        path.name for path in reference.glob('*_confidences.json')
        if path.is_file() and not path.name.endswith('_summary_confidences.json')
    }
    candidates = {
        path.name for path in candidate.glob('*_confidences.json')
        if path.is_file() and not path.name.endswith('_summary_confidences.json')
    }
    if not references:
        raise ValueError(f'No full confidence files found in {reference}')
    if references != candidates:
        missing = ', '.join(sorted(references - candidates)) or 'none'
        extra = ', '.join(sorted(candidates - references)) or 'none'
        raise ValueError(f'Confidence files differ. Missing in candidate: {missing}. Extra: {extra}.')
    return [(reference / name, candidate / name) for name in sorted(references)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help='Reference confidence JSON file or directory')
    parser.add_argument('candidate', type=Path, help='Candidate confidence JSON file or directory')
    parser.add_argument('--chains', nargs=2, default=('A', 'B'), metavar=('CHAIN_A', 'CHAIN_B'))
    parser.add_argument('--pae-cutoff', type=float, default=DEFAULT_CUTOFF, help='Strict PAE cutoff in angstroms')
    parser.add_argument('--atol', type=float, default=DEFAULT_ATOL, help='Absolute ipSAE tolerance in each direction')
    args = parser.parse_args(argv)
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error('The ipSAE tolerance must be finite and nonnegative')

    failed = 0
    positive = 0
    try:
        pairs = matching_files(args.reference, args.candidate)
        for reference, candidate in pairs:
            want, reference_counts = read_scores(reference, args.chains, args.pae_cutoff)
            got, candidate_counts = read_scores(candidate, args.chains, args.pae_cutoff)
            if reference_counts != candidate_counts:
                raise ValueError(f'{candidate}: chain lengths {candidate_counts} differ from {reference_counts}')
            delta = [abs(a - b) for a, b in zip(want, got)]
            failed += max(delta) > args.atol
            positive += any(score > 0.0 for score in want)
            print(f'{reference.name}: ' + ', '.join(
                f'{left}->{right} {a:.8f} -> {b:.8f} (abs error {diff:.3g})'
                for left, right, a, b, diff in zip(args.chains, reversed(args.chains), want, got, delta)
            ))
    except ValueError as error:
        parser.error(str(error))
    print(f'{len(pairs) - failed}/{len(pairs)} passed at {args.atol:g} absolute tolerance. '
          f'{positive}/{len(pairs)} references had nonzero ipSAE.')
    return int(failed != 0)


if __name__ == '__main__':
    raise SystemExit(main())
