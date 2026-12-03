#!/usr/bin/env python3
"""
Build a perturbation-embedding table for CONCERT from the BoevaLab Gene-Embedding-Hub.

The Hub (https://huggingface.co/spaces/BoevaLab/Gene-Embedding-Hub) packages ~60 gene / protein
embeddings, all for HUMAN genes keyed by unversioned Ensembl gene ID, in the dataset repo
BoevaLab/Gene-Embedding-Hub-dataset:

    data/embeddings/<id>/embeddings.npz   (key "embeddings", row-aligned with genes.tsv)
    data/embeddings/<id>/genes.tsv        (column "ensembl_gene_id")
    data/master_gene_table.csv            (Ensembl <-> HGNC / Entrez / symbol)

SPAC-seq is a MOUSE screen, so each perturbation target (a mouse gene symbol such as "Tgfbr2")
is mapped to human Ensembl IDs through the MGI mouse-human homology report
(HOM_MouseHumanSequence.rpt: mouse symbol -> homology class -> human HGNC ID / Entrez ID ->
master table Ensembl ID), falling back to an upper-cased symbol match against the HGNC approved
symbol. A target with several human orthologs present in the embedding gets their mean (the
Hub's own rule for many-to-one mappings), flagged as "1:many" in the mapping report.

Output (per embedding id), written to --out_dir:
    <id>.npz              symbols (mouse labels), embeddings (n, D) float32, meta (json str)
    <id>_mapping.tsv      one row per perturbation label: ortholog route, human IDs, status

The .npz is what `run_concert_spac.py --pert_emb_file` reads.

Examples
--------
    # list the catalog
    python build_pert_embedding_table.py --list

    # labels straight from the CONCERT training sections (obs["perturbation"])
    python build_pert_embedding_table.py --embedding_id esm2 genept_ada_conservative \
        --labels_from $CONCERT_DATA_DIR/spacseq/raw/raw_output_1-*.h5ad \
        --out_dir $CONCERT_DATA_DIR/pert_embeddings

    # or from the SPAC-seq portal guide matrices (var names like sgTgfbr2_1)
    python build_pert_embedding_table.py --embedding_id esm2 \
        --labels_from .../spacseq/subQ-1/perturbation/filtered_guide_bc_matrix.h5 \
        --out_dir ./pert_embeddings
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HUB_DATASET = "BoevaLab/Gene-Embedding-Hub-dataset"
HUB_CATALOG = "https://huggingface.co/spaces/BoevaLab/Gene-Embedding-Hub/resolve/main/catalog.json"
MGI_HOM = "https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt"
MGI_MRK = "https://www.informatics.jax.org/downloads/reports/MRK_List2.rpt"   # current symbol + synonyms

# Labels that are not a gene knockout (CONCERT's UNASSIGNED/CONTROL sets + "multiple").
NON_KO = {
    "unassigned", "no_guide", "unknown", "non_targeting", "nontargeting", "non-targeting",
    "control", "ctrl", "nt", "multiple", "excluded", "__basal__",
}

log = logging.getLogger("pert_emb_table")


# ---------------------------------------------------------------------------------------------
# Downloads (cached)
# ---------------------------------------------------------------------------------------------
def _fetch_url(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "concert-pert-emb/1.0"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    tmp.rename(dest)
    return dest


def _fetch_hub_file(path_in_repo: str, revision: str, cache: Path) -> Path:
    """Dataset-repo file via huggingface_hub when available (handles xet/LFS), else HTTP."""
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(HUB_DATASET, path_in_repo, repo_type="dataset",
                                    revision=revision, cache_dir=str(cache / "hf")))
    except ImportError:
        url = f"https://huggingface.co/datasets/{HUB_DATASET}/resolve/{revision}/{path_in_repo}"
        return _fetch_url(url, cache / "http" / revision / path_in_repo)


def load_catalog(cache: Path) -> list[dict]:
    return json.loads(_fetch_url(HUB_CATALOG, cache / "catalog.json").read_text())


# ---------------------------------------------------------------------------------------------
# Perturbation labels
# ---------------------------------------------------------------------------------------------
def _decode(a) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def _labels_from_h5(path: Path) -> list[str]:
    with h5py.File(path, "r") as f:
        obs = f.get("obs")
        if obs is not None and "perturbation" in obs:          # CONCERT raw_output_*.h5ad
            o = obs["perturbation"]
            if isinstance(o, h5py.Group):                       # categorical
                return _decode(o["categories"][:])
            return sorted(set(_decode(o[:])))
        # 10x-style guide matrix (SPAC-seq portal): var names "sg<Gene>_<k>"
        names = _decode(f["var"]["_index"][:])
        out = set()
        for n in names:
            g = re.sub(r"_\d+$", "", n)
            out.add(g[2:] if g.startswith("sg") else g)
        return sorted(out)


def collect_labels(sources: list[str]) -> list[str]:
    labels: set[str] = set()
    for src in sources:
        p = Path(src)
        if p.suffix == ".json":
            labels |= set(json.loads(p.read_text()).get("pert_map", {}).keys())
        elif p.suffix in {".h5ad", ".h5"}:
            labels |= set(_labels_from_h5(p))
        else:
            labels |= {l.strip() for l in p.read_text().splitlines() if l.strip()}
    ko = sorted(l for l in labels if l.lower() not in NON_KO)
    log.info("%d perturbation labels (%d after dropping non-KO labels)", len(labels), len(ko))
    return ko


# ---------------------------------------------------------------------------------------------
# Mouse -> human Ensembl
# ---------------------------------------------------------------------------------------------
def build_ortholog_map(labels: list[str], master: pd.DataFrame, cache: Path, species: str):
    """label -> (list of human Ensembl IDs, route)."""
    hgnc2ens = {h: e for h, e in zip(master["hgnc_id"], master["ensembl_gene_id"]) if isinstance(h, str)}
    entrez2ens = {}
    for ez, e in zip(master["entrez_id"], master["ensembl_gene_id"]):
        if pd.notna(ez):
            entrez2ens[str(int(float(ez)))] = e
    sym2ens: dict[str, set] = defaultdict(set)
    for col in ("hgnc_approved_symbol", "gene_symbol"):
        for s, e in zip(master[col], master["ensembl_gene_id"]):
            if isinstance(s, str):
                sym2ens[s.upper()].add(e)

    out: dict[str, tuple[list[str], str]] = {}
    if species == "human":
        for l in labels:
            ens = sorted(sym2ens.get(l.upper(), set()))
            out[l] = (ens, "symbol" if ens else "none")
        return out

    hom = pd.read_csv(_fetch_url(MGI_HOM, cache / "HOM_MouseHumanSequence.rpt"), sep="\t", dtype=str)
    mouse = hom[hom["NCBI Taxon ID"] == "10090"]
    human = hom[hom["NCBI Taxon ID"] == "9606"]
    m_sym2key: dict[str, set] = defaultdict(set)
    for s, k in zip(mouse["Symbol"], mouse["DB Class Key"]):
        m_sym2key[s].add(k)
        m_sym2key[s.upper()].add(k)
    key2human = defaultdict(list)
    for k, h, ez in zip(human["DB Class Key"], human["HGNC ID"], human["EntrezGene ID"]):
        key2human[k].append((h, ez))

    # Guide libraries often use retired symbols (Car12 -> Ca12, Slc9a3r1 -> Nherf1). Resolve a
    # label through MGI's synonym list ONLY when it is not itself a current symbol, and only when
    # the synonym points to exactly one current gene.
    mrk = pd.read_csv(_fetch_url(MGI_MRK, cache / "MRK_List2.rpt"), sep="\t", dtype=str,
                      usecols=["Marker Symbol", "Status", "Marker Type",
                               "Marker Synonyms (pipe-separated)"])
    mrk = mrk[(mrk["Status"] == "O") & (mrk["Marker Type"] == "Gene")]
    syn2cur: dict[str, set] = defaultdict(set)
    for cur, syns in zip(mrk["Marker Symbol"], mrk["Marker Synonyms (pipe-separated)"]):
        if isinstance(syns, str):
            for sy in syns.split("|"):
                syn2cur[sy.strip()].add(cur)

    for l in labels:
        keys = m_sym2key.get(l) or m_sym2key.get(l.upper()) or set()
        route = "mgi"
        if not keys and len(syn2cur.get(l, ())) == 1:
            cur = next(iter(syn2cur[l]))
            keys = m_sym2key.get(cur, set())
            route = f"mgi_synonym:{cur}"
        ens = set()
        for k in keys:
            for h, ez in key2human.get(k, []):
                e = hgnc2ens.get(h) if isinstance(h, str) else None
                if e is None and isinstance(ez, str):
                    e = entrez2ens.get(ez)
                if e is not None:
                    ens.add(e)
        if ens:
            out[l] = (sorted(ens), route)
        else:
            ens = sorted(sym2ens.get(l.upper(), set()))
            out[l] = (ens, "uppercase_symbol" if ens else "none")
    return out


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def build_one(emb_id: str, catalog: dict, labels: list[str], orth: dict, out_dir: Path,
              cache: Path, revision: str | None) -> None:
    entry = catalog.get(emb_id)
    if entry is None:
        raise SystemExit(f"unknown embedding id {emb_id!r}; run --list")
    rev = revision or entry.get("source_revision") or "main"
    dpath = entry.get("dataset_path", f"data/embeddings/{emb_id}")
    emb_file = _fetch_hub_file(f"{dpath}/embeddings.npz", rev, cache)
    genes_file = _fetch_hub_file(f"{dpath}/genes.tsv", rev, cache)
    E = np.load(emb_file)["embeddings"].astype(np.float32)
    genes = pd.read_csv(genes_file, sep="\t")["ensembl_gene_id"].astype(str).tolist()
    if len(genes) != E.shape[0]:
        raise SystemExit(f"{emb_id}: genes.tsv ({len(genes)}) and embeddings ({E.shape}) misaligned")
    row = {g: i for i, g in enumerate(genes)}

    syms, vecs, rows = [], [], []
    for l in labels:
        ens, route = orth.get(l, ([], "none"))
        hit = [e for e in ens if e in row]
        status = "ok" if len(hit) == 1 else ("1:many" if len(hit) > 1 else
                                             ("not_in_embedding" if ens else "no_ortholog"))
        if hit:
            syms.append(l)
            vecs.append(E[[row[e] for e in hit]].mean(0))
        rows.append(dict(label=l, route=route, human_ensembl=";".join(ens),
                         in_embedding=";".join(hit), status=status))

    emb = np.stack(vecs).astype(np.float32) if vecs else np.zeros((0, E.shape[1]), np.float32)
    n_zero = int((np.abs(emb).sum(1) == 0).sum())
    meta = dict(embedding_id=emb_id, name=entry.get("name"), modality=entry.get("modality"),
                dim=int(E.shape[1]), hub_dataset=HUB_DATASET, revision=rev,
                n_labels=len(labels), n_covered=len(syms), zero_rows=n_zero,
                species_mapping="mgi_hom+uppercase_fallback")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{emb_id}.npz", symbols=np.array(syms, dtype=str),
                        embeddings=emb, meta=json.dumps(meta))
    with open(out_dir / f"{emb_id}_mapping.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    by = pd.Series([r["status"] for r in rows]).value_counts().to_dict()
    log.info("%-40s dim=%-5d covered %d/%d (%.1f%%)  %s", emb_id, E.shape[1], len(syms), len(labels),
             100 * len(syms) / max(len(labels), 1), by)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embedding_id", nargs="+", default=["esm2"], help="Hub ids (see --list)")
    p.add_argument("--labels_from", nargs="+", help=".h5ad (obs/perturbation), guide .h5, pert_map.json or .txt")
    p.add_argument("--out_dir", type=Path, default=Path("pert_embeddings"))
    p.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "concert_pert_emb")
    p.add_argument("--revision", default=None, help="dataset revision (default: catalog's pinned one)")
    p.add_argument("--species", choices=["mouse", "human"], default="mouse")
    p.add_argument("--list", action="store_true", help="print the Hub catalog and exit")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    for _noisy in ("httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    catalog = {e["id"]: e for e in load_catalog(a.cache_dir)}
    if a.list:
        for e in sorted(catalog.values(), key=lambda e: (e.get("modality", ""), e["id"])):
            print(f"{e['id']:55s} {e.get('modality',''):24s} dim={e.get('n_dims')!s:6s} "
                  f"genes={e.get('n_genes')}")
        return
    if not a.labels_from:
        p.error("--labels_from is required")

    labels = collect_labels(a.labels_from)
    master = pd.read_csv(_fetch_hub_file("data/master_gene_table.csv", "main", a.cache_dir),
                         usecols=["ensembl_gene_id", "gene_symbol", "hgnc_approved_symbol",
                                  "hgnc_id", "entrez_id"], dtype={"entrez_id": str})
    orth = build_ortholog_map(labels, master, a.cache_dir, a.species)
    n_orth = sum(1 for v in orth.values() if v[0])
    log.info("ortholog map: %d/%d labels -> >=1 human Ensembl ID", n_orth, len(labels))
    for emb_id in a.embedding_id:
        build_one(emb_id, catalog, labels, orth, a.out_dir, a.cache_dir, a.revision)


if __name__ == "__main__":
    sys.exit(main())
