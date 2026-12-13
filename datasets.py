"""Empirical networks used in Section 7.  Each loader returns an undirected
networkx graph *before* preprocessing (direction, weights, loops and repeated
edges are dropped later in nbstats.core2_giant).

Distribution sources (git commit recorded for reproducibility):
  SNAP   : github.com/snap-stanford/snap, commit 6924a035aabd1ce0a547b94e995e142f29eb5040, folder examples/
  HYP    : github.com/HazyResearch/hyperbolics, commit 59f79b1225775e3deb5b1f7c4238bf539648a329, folder data/edges/
           (edge-list copies of the Newman / Network Repository / SNAP data sets)
  KC     : github.com/benedekrozemberczki/karateclub, commit cb46a91df8dcbeb2570debcf6a9d0c518107a2de, folder dataset/node_level/
  NX     : networkx 3.7 built-in data
  PYGSP  : PyGSP 0.6.1 built-in data (pygsp.graphs.Minnesota)
Set NETDATA to the folder containing the three clones (default /home/claude/netdata).
"""
import hashlib
import os
import networkx as nx

ROOT = os.environ.get("NETDATA", "/home/claude/netdata")
SNAP = os.path.join(ROOT, "snap", "examples")
HYP = os.path.join(ROOT, "hyp", "data", "edges")
KC = os.path.join(ROOT, "kc", "dataset", "node_level")


def _edges(path, sep=None, skip_header=False, comment="#"):
    G = nx.Graph()
    with open(path) as fh:
        if skip_header:
            next(fh)
        for line in fh:
            if not line.strip() or line.startswith(comment) or line.startswith("%"):
                continue
            a, b = line.replace(",", " ").split()[:2]
            G.add_edge(int(a), int(b))
    return G


def _minnesota():
    import pygsp
    W = pygsp.graphs.Minnesota().W
    return nx.from_scipy_sparse_array(W)


# name: (category, distribution, relative path or None, loader, original reference key)
NETWORKS = {
    "Les Mis\\'erables":     ("social", "NX", None, lambda: nx.les_miserables_graph(), "Knuth1993"),
    "Dolphins":              ("social", "HYP", "network datasets/dolphins.gml.edges", None, "Lusseau2003"),
    "Jazz musicians":        ("social", "HYP", "network datasets/jazz.edges", None, "GleiserDanon2003"),
    "College football":      ("social", "HYP", "network datasets/football.gml.edges", None, "GirvanNewman2002"),
    "Facebook ego (fb1)":    ("online", "SNAP", "circles/fb1.edges", None, "McAuleyLeskovec2012"),
    "Facebook ego (all)":    ("online", "HYP", "facebook_combined.edges", None, "McAuleyLeskovec2012"),
    "Political blogs":       ("online", "HYP", "network datasets/polblogs.gml.edges", None, "AdamicGlance2005"),
    "LastFM Asia":           ("online", "KC", "lastfm/edges.csv", None, "RozemberczkiSarkar2020"),
    "Twitch (ENGB)":         ("online", "KC", "twitch/edges.csv", None, "RozemberczkiAllenSarkar2021"),
    "Deezer Europe":         ("online", "KC", "deezer/edges.csv", None, "RozemberczkiSarkar2020"),
    "Facebook pages":        ("online", "KC", "facebook/edges.csv", None, "RozemberczkiAllenSarkar2021"),
    "GitHub developers":     ("online", "KC", "github/edges.csv", None, "RozemberczkiAllenSarkar2021"),
    "Network science":       ("collaboration", "HYP", "network datasets/netscience.gml.edges", None, "Newman2006"),
    "arXiv GR-QC":           ("collaboration", "HYP", "grqc.edges", None, "LeskovecKleinbergFaloutsos2007"),
    "Cond-mat":              ("collaboration", "HYP", "network datasets/cond-mat.gml.edges", None, "Newman2001"),
    "Internet AS":           ("technological", "SNAP", "as20graph.txt", None, "LeskovecKleinbergFaloutsos2005"),
    "US power grid":         ("spatial", "HYP", "network datasets/power.gml.edges", None, "WattsStrogatz1998"),
    "Minnesota roads":       ("spatial", "PYGSP", None, _minnesota, "PyGSP"),
    "C. elegans frontal":    ("biological", "SNAP", "localmotifcluster/C-elegans-frontal.txt", None, "KaiserHilgetag2006"),
    "C. elegans neural":     ("biological", "HYP", "network datasets/celegansneural.gml.edges", None, "WattsStrogatz1998"),
    "Yeast PPI":             ("biological", "HYP", "bio-yeast.edges", None, "RossiAhmed2015"),
    "Human diseasome":       ("biological", "HYP", "bio-diseasome.edges", None, "Goh2007"),
    "Adjective--noun":       ("language", "HYP", "network datasets/adjnoun.gml.edges", None, "Newman2006"),
}


def path_of(name):
    cat, dist, rel, loader, ref = NETWORKS[name]
    if rel is None:
        return None
    base = {"SNAP": SNAP, "HYP": HYP, "KC": KC}[dist]
    return os.path.join(base, rel)


def load(name):
    cat, dist, rel, loader, ref = NETWORKS[name]
    if loader is not None:
        return loader()
    p = path_of(name)
    return _edges(p, skip_header=(dist == "KC"))


def sha256(name):
    p = path_of(name)
    if p is None:
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()
