"""Shared utilities for cross-domain finite-pool optimization validation.

The module deliberately separates candidate features/targets from LLM prior
scores.  A target is used only by the offline oracle and by post-hoc metrics;
the LLM prompt sees task descriptions and candidate *levels*, never labels.
"""
from __future__ import annotations

import gzip
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RAW_GOLLUM = ROOT / "submission" / "external" / "gollum_data"
RAW_MATBENCH = ROOT / "submission" / "external" / "matbench_data"
RAW_ADDITIONAL = ROOT / "submission" / "external" / "additional_data" / "raw"
PREPARED = ROOT / "submission" / "external" / "cross_domain_prepared"
RESULTS = ROOT / "submission" / "results" / "supporting" / "cross_domain"


TASKS = {
    "ocm": {
        "label": "OCM catalyst",
        "domain": "Catalysis/materials",
        "objective": "maximize C2 product yield in oxidative coupling of methane",
        "target": "C2 yield",
        "direction": "max",
        "source": "GOLLuM c2-yield",
    },
    "steel_strength": {
        "label": "Steel strength",
        "domain": "Metallurgy",
        "objective": "maximize experimentally measured yield strength",
        "target": "yield strength (MPa)",
        "direction": "max",
        "source": "matbench_steels",
    },
    "perovskites": {
        "label": "Perovskite stability",
        "domain": "Materials",
        "objective": "minimize perovskite formation energy",
        "target": "formation energy (eV/cell)",
        "direction": "min",
        "source": "matbench_perovskites",
    },
    "jdft2d": {
        "label": "2D exfoliation",
        "domain": "2D materials",
        "objective": "minimize exfoliation energy of a two-dimensional material",
        "target": "exfoliation energy (meV/atom)",
        "direction": "min",
        "source": "matbench_jdft2d",
    },
    "oer": {
        "label": "OER catalyst",
        "domain": "Catalysis",
        "objective": "maximize the supplied negative-overpotential objective for an oxygen-evolution catalyst",
        "target": "negative overpotential objective",
        "direction": "max",
        "source": "GOLLuM oer",
    },
    "photoswitch": {
        "label": "Photoswitch",
        "domain": "Molecular design",
        "objective": "maximize the pi-pi* transition wavelength of an organic photoswitch",
        "target": "pi-pi* transition wavelength (nm)",
        "direction": "max",
        "source": "GOLLuM photoswitches",
    },
    "matbench_expt_gap": {
        "label": "Experimental semiconductor band gap",
        "domain": "Semiconductor materials",
        "objective": "maximize experimentally measured semiconductor band gap",
        "target": "experimental band gap (eV)",
        "direction": "max",
        "source": "Matbench expt_gap",
    },
    "matbench_mp_gap": {
        "label": "Materials Project PBE band gap",
        "domain": "Semiconductor materials",
        "objective": "maximize the DFT-PBE band gap of a semiconductor material",
        "target": "PBE band gap (eV)",
        "direction": "max",
        "source": "Matbench mp_gap; fixed 20,000-candidate subset",
    },
    "jarvis_2d_gap": {
        "label": "JARVIS-DFT 2D band gap",
        "domain": "Two-dimensional semiconductor materials",
        "objective": "maximize the OptB88vdW band gap of a two-dimensional material",
        "target": "OptB88vdW band gap (eV)",
        "direction": "max",
        "source": "JARVIS-DFT 2D",
    },
    "battery_voltage": {
        "label": "Battery electrode voltage",
        "domain": "Battery materials",
        "objective": "maximize the average voltage of a battery electrode pair",
        "target": "average voltage (V)",
        "direction": "max",
        "source": "Materials Project electrode public copy via GATGNN-VOLTAGE",
    },

}


@dataclass
class PreparedTask:
    name: str
    X: np.ndarray
    utility: np.ndarray
    raw_target: np.ndarray
    prior_membership: np.ndarray
    metadata: dict


def _load_matbench(name: str) -> tuple[list, list[float]]:
    path = RAW_MATBENCH / f"matbench_{name}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        obj = json.load(fh)
    return [row[0] for row in obj["data"]], [float(row[1]) for row in obj["data"]]


def _element_properties(symbol: str) -> np.ndarray:
    from rdkit import Chem

    pt = Chem.GetPeriodicTable()
    z = int(pt.GetAtomicNumber(str(symbol)))
    if z <= 0:
        return np.zeros(6, dtype=float)
    return np.array([
        z,
        float(pt.GetAtomicWeight(z)),
        float(pt.GetNOuterElecs(z)),
        float(pt.GetDefaultValence(z)),
        float(pt.GetRcovalent(z)),
        float(pt.GetRvdw(z)),
    ], dtype=float)


def _composition_features(compositions: list[dict[str, float]], extra: np.ndarray | None = None) -> np.ndarray:
    elements = sorted({e for comp in compositions for e in comp})
    rows = []
    for comp in compositions:
        total = sum(max(0.0, float(v)) for v in comp.values()) or 1.0
        frac = {e: max(0.0, float(v)) / total for e, v in comp.items()}
        props = np.vstack([_element_properties(e) for e in frac])
        w = np.array([frac[e] for e in frac], dtype=float)
        mean = np.sum(props * w[:, None], axis=0)
        std = np.sqrt(np.sum(((props - mean) ** 2) * w[:, None], axis=0))
        onehot = np.array([frac.get(e, 0.0) for e in elements], dtype=float)
        rows.append(np.r_[mean, std, len(frac), onehot])
    X = np.asarray(rows, dtype=np.float32)
    if extra is not None:
        X = np.column_stack([X, np.asarray(extra, dtype=np.float32)])
    return X


def _axis_matrix(assignments: list[list[dict[str, float]]], axes: list[dict]) -> np.ndarray:
    """Build a candidate-by-level membership matrix for all prior axes."""
    n = len(assignments)
    total = sum(len(axis["levels"]) for axis in axes)
    out = np.zeros((n, total), dtype=np.float32)
    offset = 0
    for j, axis in enumerate(axes):
        lookup = {str(v): i for i, v in enumerate(axis["levels"])}
        for i, candidate_axes in enumerate(assignments):
            mapping = candidate_axes[j]
            denom = sum(max(0.0, float(v)) for v in mapping.values()) or 1.0
            for level, value in mapping.items():
                if str(level) in lookup:
                    out[i, offset + lookup[str(level)]] = max(0.0, float(value)) / denom
        axis["start"] = offset
        axis["end"] = offset + len(axis["levels"])
        offset = axis["end"]
    return out


def _categorical_numeric_features(df: pd.DataFrame, categorical: list[str], numeric: list[str]) -> np.ndarray:
    cat = pd.get_dummies(df[categorical].astype(str), prefix=categorical, dtype=float)
    num = df[numeric].astype(float).copy()
    for c in numeric:
        sd = float(num[c].std(ddof=0))
        num[c] = (num[c] - float(num[c].mean())) / (sd if sd > 1e-12 else 1.0)
    return np.column_stack([cat.to_numpy(dtype=float), num.to_numpy(dtype=float)]).astype(np.float32)


def _single_level_axes(df: pd.DataFrame, columns: list[str], descriptions: dict[str, str]) -> tuple[list[dict], list[list[dict[str, float]]]]:
    axes = []
    for c in columns:
        levels = sorted(df[c].astype(str).unique().tolist())
        axes.append({"name": c, "description": descriptions.get(c, c), "levels": levels})
    assignments = [[{str(row[c]): 1.0} for c in columns] for _, row in df.iterrows()]
    return axes, assignments


def prepare_ocm() -> PreparedTask:
    df = pd.read_csv(RAW_GOLLUM / "c2_yield_data.csv")
    categorical = ["sup", "m1", "m2", "m3"]
    numeric = ["m1_mol", "m2_mol", "m3_mol", "react_temp", "flow_vol", "ar_vol", "ch4_vol", "o2_vol", "contact"]
    cols = categorical + numeric
    descriptions = {
        "sup": "catalyst support",
        "m1": "primary catalyst element", "m2": "secondary catalyst element", "m3": "tertiary catalyst element",
        "m1_mol": "primary element molar amount", "m2_mol": "secondary element molar amount", "m3_mol": "tertiary element molar amount",
        "react_temp": "reaction temperature", "flow_vol": "total flow volume", "ar_vol": "argon flow",
        "ch4_vol": "methane flow", "o2_vol": "oxygen flow", "contact": "contact-time setting",
    }
    axes, assignments = _single_level_axes(df, cols, descriptions)
    X = _categorical_numeric_features(df, categorical, numeric)
    raw = df["objective"].to_numpy(dtype=float)
    return PreparedTask("ocm", X, raw.copy(), raw, _axis_matrix(assignments, axes), {"axes": axes})


def prepare_oer() -> PreparedTask:
    df = pd.read_csv(RAW_GOLLUM / "oer_data.csv")
    cols = ["ni_load", "fe_load", "co_load", "mn_load", "ce_load", "la_load"]
    descriptions = {c: f"{c.split('_')[0].capitalize()} catalyst loading" for c in cols}
    axes, assignments = _single_level_axes(df, cols, descriptions)
    X = df[cols].to_numpy(dtype=np.float32)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
    raw = df["objective"].to_numpy(dtype=float)
    return PreparedTask("oer", X, raw.copy(), raw, _axis_matrix(assignments, axes), {"axes": axes})


def _formula_composition(formula: str) -> dict[str, float]:
    """Parse common inorganic formulas, including simple parenthesized groups."""
    tokens = re.findall(r"[A-Z][a-z]?|\(|\)|[-+]?(?:\d+\.?\d*|\.\d+)", str(formula).replace(" ", ""))
    stack: list[dict[str, float]] = [{}]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "(":
            stack.append({}); i += 1; continue
        if tok == ")":
            group = stack.pop() if len(stack) > 1 else {}
            mult = 1.0
            if i + 1 < len(tokens) and re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)", tokens[i + 1]):
                mult = float(tokens[i + 1]); i += 1
            for e, v in group.items(): stack[-1][e] = stack[-1].get(e, 0.0) + v * mult
            i += 1; continue
        if re.fullmatch(r"[A-Z][a-z]?", tok):
            mult = 1.0
            if i + 1 < len(tokens) and re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)", tokens[i + 1]):
                mult = float(tokens[i + 1]); i += 1
            stack[-1][tok] = stack[-1].get(tok, 0.0) + mult
        i += 1
    return stack[0]


def prepare_steel() -> PreparedTask:
    formulas, target = _load_matbench("steels")
    comps = [_formula_composition(x) for x in formulas]
    X = _composition_features(comps)
    levels = sorted({e for c in comps for e in c})
    axes = [{"name": "alloy_element", "description": "alloying element contribution to high steel yield strength", "levels": levels}]
    assignments = [[c] for c in comps]
    raw = np.asarray(target, dtype=float)
    return PreparedTask("steel_strength", X, raw.copy(), raw, _axis_matrix(assignments, axes), {"axes": axes})


def _structure_composition(structure: dict) -> dict[str, float]:
    comp: dict[str, float] = {}
    for site in structure["sites"]:
        for sp in site["species"]:
            e = str(sp["element"])
            comp[e] = comp.get(e, 0.0) + float(sp.get("occu", 1.0))
    return comp


def _structure_extra(structures: list[dict]) -> np.ndarray:
    rows = []
    for s in structures:
        lat = s["lattice"]
        a, b, c = float(lat["a"]), float(lat["b"]), float(lat["c"])
        volume = float(lat["volume"])
        n = len(s["sites"])
        comp = _structure_composition(s)
        mass = sum(_element_properties(e)[1] * v for e, v in comp.items())
        rows.append([a, b, c, volume, n, mass / max(volume, 1e-9),
                     max(a, b, c) / max(min(a, b, c), 1e-9), c / max(a, b, 1e-9)])
    arr = np.asarray(rows, dtype=float)
    return ((arr - arr.mean(axis=0)) / np.where(arr.std(axis=0) > 1e-12, arr.std(axis=0), 1.0)).astype(np.float32)


def prepare_perovskites() -> PreparedTask:
    structures, target = _load_matbench("perovskites")
    comps = [_structure_composition(s) for s in structures]
    X = _composition_features(comps, _structure_extra(structures))
    role_levels = [set(), set(), set()]
    assignments = []
    for s in structures:
        labels = [str(site["label"]) for site in s["sites"]]
        role_levels[0].add(labels[0]); role_levels[1].add(labels[1]); role_levels[2].update(labels[2:])
        x_counts: dict[str, float] = {}
        for x in labels[2:]: x_counts[x] = x_counts.get(x, 0.0) + 1.0
        assignments.append([{labels[0]: 1.0}, {labels[1]: 1.0}, x_counts])
    axes = [
        {"name": "A_site", "description": "first cation-site element in an ABX3-like perovskite", "levels": sorted(role_levels[0])},
        {"name": "B_site", "description": "second cation-site element in an ABX3-like perovskite", "levels": sorted(role_levels[1])},
        {"name": "X_site", "description": "anion-site element contribution", "levels": sorted(role_levels[2])},
    ]
    raw = np.asarray(target, dtype=float)
    return PreparedTask("perovskites", X, -raw, raw, _axis_matrix(assignments, axes), {"axes": axes})


def prepare_jdft2d() -> PreparedTask:
    structures, target = _load_matbench("jdft2d")
    comps = [_structure_composition(s) for s in structures]
    X = _composition_features(comps, _structure_extra(structures))
    levels = sorted({e for c in comps for e in c})
    axes = [{"name": "constituent_element", "description": "element contribution to low exfoliation energy and layered two-dimensional stability", "levels": levels}]
    assignments = [[c] for c in comps]
    raw = np.asarray(target, dtype=float)
    return PreparedTask("jdft2d", X, -raw, raw, _axis_matrix(assignments, axes), {"axes": axes})


def prepare_photoswitch() -> PreparedTask:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator

    df = pd.read_csv(RAW_GOLLUM / "photoswitches.csv.gz").dropna().reset_index(drop=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    rows, keep = [], []
    for i, smi in enumerate(df["SMILES"].astype(str)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = generator.GetFingerprint(mol)
        arr = np.zeros(512, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        desc = [Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
                Lipinski.RingCount(mol), Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol)]
        rows.append(np.r_[arr, desc]); keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    X = np.asarray(rows, dtype=np.float32)
    X[:, -6:] = (X[:, -6:] - X[:, -6:].mean(axis=0)) / np.where(X[:, -6:].std(axis=0) > 1e-12, X[:, -6:].std(axis=0), 1.0)
    smiles = df["SMILES"].astype(str).tolist()
    axes = [{"name": "photoswitch_smiles", "description": "organic photoswitch molecular structure", "levels": smiles, "batch_size": 40}]
    assignments = [[{s: 1.0}] for s in smiles]
    raw = df["Pi-Pi* Transition Wavelength"].to_numpy(dtype=float)
    return PreparedTask("photoswitch", X, raw.copy(), raw, _axis_matrix(assignments, axes), {"axes": axes})


def _load_additional_matbench(name: str) -> tuple[list, list[float]]:
    path = RAW_ADDITIONAL / f"matbench_{name}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        obj = json.load(fh)
    return [row[0] for row in obj["data"]], [float(row[1]) for row in obj["data"]]


def prepare_matbench_expt_gap() -> PreparedTask:
    formulas, target = _load_additional_matbench("expt_gap")
    comps = [_formula_composition(x) for x in formulas]
    X = _composition_features(comps)
    levels = sorted({e for c in comps for e in c})
    axes = [{"name": "constituent_element", "description": "element contribution to a large experimental semiconductor band gap", "levels": levels}]
    assignments = [[c] for c in comps]
    raw = np.asarray(target, dtype=float)
    return PreparedTask("matbench_expt_gap", X, raw.copy(), raw, _axis_matrix(assignments, axes), {"axes": axes})


def prepare_matbench_mp_gap() -> PreparedTask:
    structures, target = _load_additional_matbench("mp_gap")
    rng = np.random.default_rng(20260919)
    cap = 20000
    if len(structures) > cap:
        keep = np.sort(rng.choice(len(structures), size=cap, replace=False))
        structures = [structures[i] for i in keep]
        target = [target[i] for i in keep]
    comps = [_structure_composition(s) for s in structures]
    X = _composition_features(comps, _structure_extra(structures))
    levels = sorted({e for c in comps for e in c})
    axes = [{"name": "constituent_element", "description": "element contribution to a large DFT-PBE semiconductor band gap", "levels": levels}]
    assignments = [[c] for c in comps]
    raw = np.asarray(target, dtype=float)
    meta = {"axes": axes, "sampling": "fixed uniform 20,000-candidate subset from the 106,113-entry Matbench pool", "sample_seed": 20260919}
    return PreparedTask("matbench_mp_gap", X, raw.copy(), raw, _axis_matrix(assignments, axes), meta)


def _jarvis_composition(atoms: dict) -> dict[str, float]:
    comp: dict[str, float] = {}
    for e in atoms.get("elements", []): comp[str(e)] = comp.get(str(e), 0.0) + 1.0
    return comp


def _jarvis_extra(atoms_list: list[dict]) -> np.ndarray:
    rows = []
    for a in atoms_list:
        abc = [float(x) for x in a.get("abc", [1.0, 1.0, 1.0])]
        mat = np.asarray(a.get("lattice_mat", np.eye(3)), dtype=float)
        vol = abs(float(np.linalg.det(mat))) if mat.shape == (3, 3) else float(np.prod(abc))
        n = len(a.get("elements", []))
        rows.append([*abc, vol, n, max(abc) / max(min(abc), 1e-9), abc[2] / max(abc[0], abc[1], 1e-9)])
    arr = np.asarray(rows, dtype=float)
    return ((arr - arr.mean(axis=0)) / np.where(arr.std(axis=0) > 1e-12, arr.std(axis=0), 1.0)).astype(np.float32)


def prepare_jarvis_2d_gap() -> PreparedTask:
    path = RAW_ADDITIONAL / "jarvis_2d_extract" / "d2-12-12-2022.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    records = [r for r in records if isinstance(r.get("optb88vdw_bandgap"), (int, float)) and r.get("atoms")]
    comps = [_jarvis_composition(r["atoms"]) for r in records]
    X = _composition_features(comps, _jarvis_extra([r["atoms"] for r in records]))
    levels = sorted({e for c in comps for e in c})
    axes = [{"name": "constituent_element", "description": "element contribution to a large OptB88vdW band gap in a two-dimensional material", "levels": levels}]
    assignments = [[c] for c in comps]
    raw = np.asarray([float(r["optb88vdw_bandgap"]) for r in records], dtype=float)
    return PreparedTask("jarvis_2d_gap", X, raw.copy(), raw, _axis_matrix(assignments, axes), {"axes": axes, "n_source_records": len(records)})


def prepare_battery_voltage() -> PreparedTask:
    path = RAW_ADDITIONAL / "electrodes.csv"
    df = pd.read_csv(path).dropna(subset=["high_formula", "low_formula", "avg_voltage", "battery_id"]).reset_index(drop=True)
    high = [_formula_composition(x) for x in df["high_formula"].astype(str)]
    low = [_formula_composition(x) for x in df["low_formula"].astype(str)]
    all_comps = high + low
    comp_features = _composition_features(all_comps)
    n = len(df)
    high_x, low_x = comp_features[:n], comp_features[n:]
    ions = df["battery_id"].astype(str).str.rsplit("_", n=1).str[-1].tolist()
    ion_levels = sorted(set(ions))
    ion_onehot = np.asarray([[1.0 if ion == level else 0.0 for level in ion_levels] for ion in ions], dtype=np.float32)
    X = np.column_stack([high_x, low_x, ion_onehot]).astype(np.float32)
    host_levels = sorted({e for c in high for e in c})
    axes = [
        {"name": "working_ion", "description": "working ion in a battery electrode pair and its effect on average voltage", "levels": ion_levels},
        {"name": "host_element", "description": "host electrode element contribution to high average voltage", "levels": host_levels},
    ]
    assignments = [[{ions[i]: 1.0}, high[i]] for i in range(n)]
    raw = df["avg_voltage"].to_numpy(dtype=float)
    return PreparedTask("battery_voltage", X, raw.copy(), raw, _axis_matrix(assignments, axes), {"axes": axes, "n_source_records": len(df)})


PREPARERS = {
    "ocm": prepare_ocm,
    "steel_strength": prepare_steel,
    "perovskites": prepare_perovskites,
    "jdft2d": prepare_jdft2d,
    "oer": prepare_oer,
    "photoswitch": prepare_photoswitch,
    "matbench_expt_gap": prepare_matbench_expt_gap,
    "matbench_mp_gap": prepare_matbench_mp_gap,
    "jarvis_2d_gap": prepare_jarvis_2d_gap,
    "battery_voltage": prepare_battery_voltage,
}


def save_task(task: PreparedTask) -> Path:
    PREPARED.mkdir(parents=True, exist_ok=True)
    meta = {**TASKS[task.name], **task.metadata, "name": task.name, "n_candidates": int(len(task.utility)),
            "n_features": int(task.X.shape[1])}
    npz = PREPARED / f"{task.name}.npz"
    np.savez_compressed(npz, X=task.X.astype(np.float32), utility=task.utility.astype(np.float64),
                        raw_target=task.raw_target.astype(np.float64),
                        prior_membership=task.prior_membership.astype(np.float32))
    (PREPARED / f"{task.name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return npz


def load_task(name: str) -> PreparedTask:
    with np.load(PREPARED / f"{name}.npz") as z:
        X = z["X"]; utility = z["utility"]; raw = z["raw_target"]; membership = z["prior_membership"]
    meta = json.loads((PREPARED / f"{name}.json").read_text(encoding="utf-8"))
    return PreparedTask(name, X, utility, raw, membership, meta)


def scores_to_prior(task: PreparedTask, score_payload: dict) -> np.ndarray:
    flat = []
    for axis in task.metadata["axes"]:
        mapping = score_payload[axis["name"]]
        flat.extend(float(mapping[str(level)]) for level in axis["levels"])
    raw = task.prior_membership @ np.asarray(flat, dtype=np.float32)
    axis_mass = np.zeros(len(task.utility), dtype=np.float32)
    for axis in task.metadata["axes"]:
        axis_mass += task.prior_membership[:, int(axis["start"]):int(axis["end"])].sum(axis=1)
    raw = raw / np.maximum(axis_mass, 1e-12)
    lo, hi = float(raw.min()), float(raw.max())
    return (raw - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(raw)


def percentile_of_values(utility: np.ndarray) -> np.ndarray:
    """Midrank percentile in [0, 100], where 100 is best."""
    from scipy.stats import rankdata

    return 100.0 * (rankdata(utility, method="average") - 1.0) / max(len(utility) - 1, 1)

