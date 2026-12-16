#!/usr/bin/env python3
"""Read and check cf-af3's fold archives: --out=<name>.parquet (vfp.affinity_fold.v2) and, with --save-trunk,
<name>.trunk.parquet (vfp.affinity_trunk.v1). af3/README.md, "The archive", is the format.

    python3 af3/archive.py fold.parquet [more.parquet ...]     check each, print a line each; exit 1 if any fails

As a module: read(path) -> (evaluation, folds); pae(fold) and token_xyz(fold) decode a fold row's arrays; check(path)
raises ValueError naming what is wrong. Needs pyarrow and numpy.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SCHEMA = b"vfp.affinity_fold.v2"
TRUNK_SCHEMA = b"vfp.affinity_trunk.v1"
IDENTITY = ("system_id", "arm", "binder_chains", "target_chains", "binder_tokens", "target_tokens")


def read(path):
    """The evaluation row and the fold rows (one a sample, in order), as dicts."""
    pf = pq.ParquetFile(path)
    meta = pf.schema_arrow.metadata or {}
    if meta.get(b"schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA.decode()} archive (schema {meta.get(b'schema')!r})")
    rows = pf.read().to_pylist()
    if not rows or rows[0]["record"] != "evaluation" or any(r["record"] != "fold" for r in rows[1:]):
        raise ValueError(f"{path}: an archive is one evaluation row, then its fold rows")
    return rows[0], rows[1:]


def step(path):
    return float((pq.read_schema(path).metadata or {}).get(b"pae_step", b"0.25"))


def pae(fold, pae_step=0.25):
    """The fold's expected PAE (angstroms), tokens x tokens, from its uint8 codes."""
    n = fold["n_tokens"]
    codes = np.frombuffer(fold["pae_u8"], dtype=np.uint8)
    if codes.size != n * n:
        raise ValueError(f"pae_u8 holds {codes.size} codes, not {n} x {n}")
    return codes.reshape(n, n).astype(np.float32) * np.float32(pae_step)


def token_xyz(fold):
    """Each token's representative atom (its only atom, else CA, else C1'), tokens x 3, or None."""
    if fold["token_xyz_f32"] is None:
        return None
    xyz = np.frombuffer(fold["token_xyz_f32"], dtype="<f4")
    if xyz.size != 3 * fold["n_tokens"]:
        raise ValueError("token_xyz_f32 is not tokens x 3")
    return xyz.reshape(-1, 3)


def check(path):
    """Every promise the writer makes (af3/src/archive.cuh), or a ValueError naming the first broken one."""
    path = Path(path)
    evaluation, folds = read(path)
    n = evaluation["n_tokens"]
    detail = json.loads(evaluation["evaluation_detail"])
    if not isinstance(detail, dict) or "protocol" not in detail:
        raise ValueError("evaluation_detail lacks the fold's protocol")
    if len(evaluation["token_chain"]) != n or len(evaluation["token_residue"]) != n:
        raise ValueError("the token axis is not n_tokens long")
    if evaluation["token_atom"] is not None and len(evaluation["token_atom"]) != n:
        raise ValueError("token_atom is not n_tokens long")
    binder, target = evaluation["binder_tokens"], evaluation["target_tokens"]
    if sorted(binder + target) != list(range(n)):
        raise ValueError("binder_tokens and target_tokens do not partition the tokens")
    chains = set(evaluation["token_chain"])
    if set(evaluation["binder_chains"]) | set(evaluation["target_chains"]) != chains:
        raise ValueError("binder_chains and target_chains are not the fold's chains")
    if [t for t in range(n) if evaluation["token_chain"][t] in evaluation["binder_chains"]] != binder:
        raise ValueError("binder_tokens are not the binder chains' tokens")
    if not folds:
        raise ValueError("no fold rows")
    s = step(path)
    for i, fold in enumerate(folds):
        if fold["sample"] != i or fold["n_tokens"] != n or any(fold[k] != evaluation[k] for k in IDENTITY):
            raise ValueError(f"fold row {i}: its sample, token count or identity differs from the evaluation's")
        if fold["structure_format"] != "cif" or not fold["structure"].startswith("data_"):
            raise ValueError(f"sample {i}: the structure is not mmCIF")
        atoms = sum(1 for line in fold["structure"].splitlines() if line.startswith(("ATOM", "HETATM")))
        if len(fold["atom_plddt"]) != atoms:
            raise ValueError(f"sample {i}: {len(fold['atom_plddt'])} atom pLDDTs for {atoms} atoms")
        for name in ("atom_plddt", "plddt"):
            v = np.asarray(fold[name] or [], dtype=np.float32)
            if not np.isfinite(v).all() or (v < 0).any() or (v > 1.0001).any():
                raise ValueError(f"sample {i}: {name} outside 0-1")
        if fold["plddt"] is not None and len(fold["plddt"]) != n:
            raise ValueError(f"sample {i}: plddt is not one a token")
        p = pae(fold, s)
        xyz = token_xyz(fold)
        if xyz is not None and not np.isfinite(xyz).all():
            raise ValueError(f"sample {i}: token coordinates are not finite")
        metrics = json.loads(fold["metrics"])
        for key in ("ptm", "ranking_score", "mean_plddt"):
            if not isinstance(metrics.get(key), (int, float)) or not math.isfinite(metrics[key]):
                raise ValueError(f"sample {i}: metrics lack a finite {key}")
        if not 0 <= metrics["mean_plddt"] <= 1:
            raise ValueError(f"sample {i}: mean_plddt is not on 0-1")
        if binder:
            for key in ("iptm", "bt_ipsae_dunbrack", "tb_ipsae_dunbrack"):
                if not isinstance(metrics.get(key), (int, float)) or not 0 <= metrics[key] <= 1:
                    raise ValueError(f"sample {i}: metrics lack {key} in 0-1")
        if p.shape != (n, n):
            raise ValueError(f"sample {i}: PAE is not tokens x tokens")
    trunk = path.with_name(path.name[: -len(".parquet")] + ".trunk.parquet")
    if trunk.exists():
        check_trunk(trunk, evaluation)
    return evaluation, folds


def check_trunk(path, evaluation=None):
    pf = pq.ParquetFile(path)
    if (pf.schema_arrow.metadata or {}).get(b"schema") != TRUNK_SCHEMA or pf.metadata.num_rows != 1:
        raise ValueError(f"{path}: not a {TRUNK_SCHEMA.decode()} file of one row")
    row = pf.read().to_pylist()[0]
    n, cs, cz = row["n_tokens"], row["single_channels"], row["pair_channels"]
    if json.loads(row["trunk_detail"]).get("encoding") != "int8-b32":
        raise ValueError("the trunk is not int8-b32")
    want = {"trunk_s_q8": ("|i1", [n, cs]), "trunk_s_scale": ("<f2", [n, cs // 32]),
            "trunk_z_q8": ("|i1", [n, n, cz]), "trunk_z_scale": ("<f2", [n, n, cz // 32])}
    for name, (dtype, shape) in want.items():
        cell = row[name]
        if cell["dtype"] != dtype or cell["shape"] != shape:
            raise ValueError(f"{name} is {cell['dtype']} {cell['shape']}, not {dtype} {shape}")
        if len(cell["data"]) != math.prod(shape) * np.dtype(dtype).itemsize:
            raise ValueError(f"{name}'s bytes differ from its shape")
    if evaluation is not None and any(row[k] != evaluation[k] for k in IDENTITY):
        raise ValueError("the trunk's identity differs from its archive's")


def dequantize(cell_codes, cell_scales):
    """A trunk tensor (float32) from its int8 codes and float16 block scales (madaba's dequantize_trunk)."""
    codes = np.frombuffer(cell_codes["data"], np.int8).reshape(cell_codes["shape"]).astype(np.float32)
    scales = np.frombuffer(cell_scales["data"], "<f2").reshape(cell_scales["shape"]).astype(np.float32)
    return (codes.reshape(*codes.shape[:-1], -1, 32) * scales[..., None]).reshape(codes.shape)


def main(paths):
    bad = 0
    for path in paths:
        try:
            evaluation, folds = check(path)
            m = [json.loads(f["metrics"]) for f in folds]
            mean = lambda k: np.mean([x[k] for x in m]) if all(k in x for x in m) else float("nan")
            print(f"{path}: ok - {evaluation['system_id']} ({evaluation['arm']}), {evaluation['n_tokens']} tokens, "
                  f"{len(folds)} samples, mean ipTM {mean('iptm'):.3f}, mean bt_ipSAE {mean('bt_ipsae_dunbrack'):.3f}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            bad += 1
            print(f"{path}: FAILED - {error}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
