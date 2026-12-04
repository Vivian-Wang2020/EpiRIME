"""Build the nine head and neck cancer gene expression datasets (tumor vs. non-malignant tissue).

Input (download from the Gene Expression Omnibus, https://www.ncbi.nlm.nih.gov/geo/):
    raw/<GSE>_series_matrix.txt.gz  for GSE12452, GSE53819, GSE59102, GSE143224, GSE107591, GSE30784, GSE25099,
                                    GSE37991, GSE13601
    raw/gpl/<GPL>.annot.gz          optional GEO platform annotation, used only for gene symbols
    raw/gpl/<GPL>_table.txt         for GPL5175, which has no GEO annotation file: the full platform table from GEO
                                    (symbols are taken from its gene_assignment column)
Output: data/geo/<NAME>.npz with
    X (n, p) float32      log2 expression of the stored probes
    y (n,) int8           1 = tumor, 0 = non-malignant tissue
    groups (n,)           patient identifier; samples of one patient are never split between training and test
    feat (p,)             probe identifiers; sym (p,) gene symbols ("///" between several, empty if unannotated)
    samples (n,)          GSM accessions
and data/geo/datasets.json with a summary of every dataset.

The candidate probes of a run are the 2000 probes with the largest variance over the training samples of its split;
this filter is applied by epirime/gene_selection.py, not here. To keep the package small, only the probes that are
candidates in at least one of runs 0 to 29 are stored by default (the same candidates, in the same order, as with all
probes, so runs 0 to 29 are reproduced exactly). Use --all to store every probe of the platform, which is needed for
runs with other indices.

    python scripts/prepare_geo.py --raw path/to/raw [--all]
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from epirime.gene_selection import D_KEEP, DATASETS, grouped_stratified_split, split_seed  # noqa: E402

OUT = ROOT / "data" / "geo"
POOL_RUNS = 30          # store the probes that are candidates in runs 0 .. POOL_RUNS - 1 (unless --all)
KEEP_ALL = False


def read_series_matrix(raw, gse):
    meta, rows, ids, header = {}, [], [], None
    in_table = False
    with gzip.open(raw / f"{gse}_series_matrix.txt.gz", "rt", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                p = [x.strip('"') for x in line.split("\t")]
                if header is None:
                    header = p
                    continue
                ids.append(p[0])
                rows.append([float(x) if x not in ("", "null", "NA", "NaN") else np.nan for x in p[1:]])
            elif line.startswith("!Sample_"):
                p = line.split("\t")
                meta.setdefault(p[0], []).append([x.strip('"') for x in p[1:]])
    return header[1:], np.array(ids), np.array(rows, dtype=float).T, meta


def char_field(meta, key):
    out = None
    for row in meta.get("!Sample_characteristics_ch1", []):
        vals = [v.split(": ", 1)[1] if v.lower().startswith(key.lower() + ": ") else None for v in row]
        out = vals if out is None else [a if a is not None else b for a, b in zip(out, vals)]
    return out


def table_symbols(f):
    """Gene symbols from the gene_assignment column of a GEO platform table (Affymetrix exon/gene arrays):
    entries separated by '///', fields by '//', the symbol is the second field."""
    sym, header = {}, None
    with open(f, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line[0] in "#!^":
                continue
            p = line.rstrip("\n").split("\t")
            if header is None:
                header = p
                i_id, i_ga = header.index("ID"), header.index("gene_assignment")
                continue
            out = []
            for e in (p[i_ga] if len(p) > i_ga else "").split("///"):
                fld = [x.strip() for x in e.split("//")]
                if len(fld) > 1 and fld[1] and fld[1] != "---" and fld[1] not in out:
                    out.append(fld[1])
            sym[p[i_id]] = "///".join(out)
    return sym


def annot_symbols(raw, gpl):
    f = raw / "gpl" / f"{gpl}.annot.gz"
    if not f.exists():
        t = raw / "gpl" / f"{gpl}_table.txt"
        return table_symbols(t) if t.exists() else {}
    sym, header = {}, None
    with gzip.open(f, "rt", errors="replace") as fh:
        for line in fh:
            if line[0] in "#!^":
                continue
            p = line.rstrip("\n").split("\t")
            if header is None:
                header = p
                i_id, i_sym = header.index("ID"), header.index("Gene symbol")
                continue
            if len(p) > i_sym:
                sym[p[i_id]] = p[i_sym]
    return sym


def finish(raw, name, gse, gpl, X, y, groups, probes, samples, info):
    X = np.asarray(X, dtype=float)
    keep = np.all(np.isfinite(X), axis=0)
    X, probes = X[:, keep], probes[keep]
    if np.nanmax(X) > 100:                       # values on a linear scale -> log2(v + 1)
        X = np.log2(np.maximum(X, 0) + 1.0)
        info["log2_applied"] = True
    n_platform = X.shape[1]
    if not KEEP_ALL:
        X, probes = candidate_pool(name, X, y, groups, probes)
    s = annot_symbols(raw, gpl)
    sym = np.array([s.get(p, "") for p in probes])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", X=X.astype(np.float32), y=np.asarray(y, dtype=np.int8),
                        groups=np.asarray(groups).astype(str), feat=probes.astype(str), sym=sym.astype(str),
                        samples=np.asarray(samples).astype(str))
    y = np.asarray(y)
    info.update(gse=gse, gpl=gpl, n=int(len(y)), n_tumor=int(y.sum()), n_normal=int(len(y) - y.sum()),
                n_patients=int(len(set(groups))), n_probes_platform=int(n_platform),
                n_probes_stored=int(X.shape[1]),
                value_range=[round(float(X.min()), 3), round(float(X.max()), 3)])
    print(name, json.dumps(info))
    return name, info


def candidate_pool(name, X, y, groups, probes):
    """Keep the probes that are among the D_KEEP probes of largest training variance in some run < POOL_RUNS."""
    k = DATASETS.index(name)
    keep = np.zeros(X.shape[1], dtype=bool)
    X32 = X.astype(np.float32).astype(float)        # the stored precision, as read by gene_selection.py
    for r in range(POOL_RUNS):
        tr, _ = grouped_stratified_split(np.asarray(y), np.asarray(groups), split_seed(k, r))
        keep[np.argsort(-X32[tr].var(axis=0), kind="stable")[:D_KEEP]] = True
    return X[:, keep], probes[keep]


def build(raw, name, gse, gpl, label_of, group_of, note):
    gsm, probes, X, meta = read_series_matrix(raw, gse)
    lab = [label_of(i, meta) for i in range(len(gsm))]
    sel = [i for i, v in enumerate(lab) if v is not None]
    return finish(raw, name, gse, gpl, X[sel], [lab[i] for i in sel], [group_of(i, meta, gsm) for i in sel],
                  probes, [gsm[i] for i in sel], dict(patients=note))


def title(meta, i):
    return meta["!Sample_title"][0][i]


def src(meta, i):
    return meta["!Sample_source_name_ch1"][0][i]


def own(i, meta, gsm):
    return gsm[i]


# (name, GEO series, platform, label rule (None = excluded), patient rule, note)
SPECS = [
    ("NPC-GSE12452", "GSE12452", "GPL570",
     lambda i, m: 1 if "carcinoma" in title(m, i) else 0, own,
     "one sample per individual"),
    ("NPC-GSE53819", "GSE53819", "GPL6480",
     lambda i, m: 1 if title(m, i).startswith("NPC PT") else 0,
     lambda i, m, g: "P" + str(int(re.search(r"-(\d+)-", title(m, i)).group(1)) % 100),
     "tumor PT-1xx and normal NCNT-2xx with the same number are treated as one patient"),
    ("LSCC-GSE59102", "GSE59102", "GPL6480",
     lambda i, m: 1 if title(m, i).startswith("Larynx") else 0,
     lambda i, m, g: re.search(r"\(\w+_(\d+)_\d+\)", title(m, i)).group(1),
     "middle field of the sample code = patient (tumor and surgical margin)"),
    ("LSCC-GSE143224", "GSE143224", "GPL5175",
     lambda i, m: 1 if "tumor" in title(m, i) else 0,
     lambda i, m, g: re.search(r"(\d+)$", title(m, i)).group(1),
     "trailing number of the title = patient"),
    ("HNSCC-GSE107591", "GSE107591", "GPL6244",
     lambda i, m: 1 if src(m, i) == "tumor" else 0,
     lambda i, m, g: re.match(r"(\d+)", title(m, i)).group(1),
     "leading number of the title = patient (paired tumor and normal)"),
    ("OSCC-GSE30784", "GSE30784", "GPL570",
     lambda i, m: {"cancer": 1, "control": 0}.get(char_field(m, "status")[i]), own,
     "one sample per individual; dysplasia samples excluded"),
    ("OSCC-GSE25099", "GSE25099", "GPL5175",
     lambda i, m: 1 if char_field(m, "disease state")[i] == "tumor" else 0, own,
     "one sample per individual"),
    ("OSCC-GSE37991", "GSE37991", "GPL6883",
     lambda i, m: 1 if title(m, i).startswith("T") else 0,
     lambda i, m, g: re.match(r"[TN](\d+)", title(m, i)).group(1),
     "T and N samples with the same number = one patient"),
    ("OSCC-GSE13601", "GSE13601", "GPL8300",
     lambda i, m: {"Tumor": 1, "Normal": 0}.get(src(m, i)),
     lambda i, m, g: re.search(r"Tongue (\d+)", title(m, i)).group(1),
     "Tongue number = patient; lymph node sample excluded"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "raw"), help="folder with the series matrix files")
    ap.add_argument("--all", action="store_true", help="store all probes instead of the candidates of runs 0-29")
    a = ap.parse_args()
    global KEEP_ALL
    KEEP_ALL = a.all
    raw = Path(a.raw)
    info = dict(build(raw, *s) for s in SPECS)
    (OUT / "datasets.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
