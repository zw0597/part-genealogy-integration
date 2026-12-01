"""Protocol 23, part C23: the typed temporal genealogy implemented as a temporal property graph in SQLite, ingested from three
native record schemas through declarative mappings, exported as AAS (V3 metamodel) submodels, and queried for containment and
tracing. Run from code/: python genealogy_store.py  (writes results/supp23/C23_*.json)"""
import json, os, sqlite3, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; OUT = HERE / "results" / "supp23"
SCHEMA = """
CREATE TABLE entity(id TEXT PRIMARY KEY, cls TEXT, source TEXT, attrs TEXT);
CREATE TABLE edge(src TEXT, rel TEXT, dst TEXT, t_from REAL, t_to REAL);
CREATE INDEX e_dst ON edge(dst, rel, t_from);
CREATE INDEX e_src ON edge(src, rel);
"""
# ----------------------------------------------------------------------------- declarative mappings (source field -> ISA-95 class, relation)
MAP_SPIN = {  # MES part record / SAP lot master / PLM revision / shop-floor assignments of the spinning line
    "part":   ("OperationsRecord", None),
    "lot":    ("MaterialLot", "consumes"),        # resolved from the corrupted lot reference
    "spin":   ("Equipment", "executedOn"),
    "lathe":  ("Equipment", "turnedOn"),
    "tool":   ("Equipment", "usesTool"),
    "lub":    ("MaterialLot", "consumes"),
    "crew":   ("PersonnelClass", "operatedBy"),
    "rev":    ("WorkDefinition", "follows"),
}
MAP_TAB = {   # Laboratory.csv of the tablet record
    "batch":         ("OperationsRecord", None),
    "api_batch":     ("MaterialLot", "consumes"),
    "smcc_batch":    ("MaterialLot", "consumes"),
    "lactose_batch": ("MaterialLot", "consumes"),
    "starch_batch":  ("MaterialLot", "consumes"),
    "code":          ("MaterialDefinition", "produces"),
    "api_code":      ("MaterialDefinition", "consumesDefinition"),
}
MAP_CMP = {   # per-wafer table of the CMP record; consumable instances from usage-counter resets
    "wafer":   ("OperationsRecord", None),
    "chamber": ("Equipment", "processedIn"),
    "stage":   ("Equipment", "processedOn"),
    "dresser": ("Equipment", "usesConsumable"),
    "head":    ("Equipment", "usesConsumable"),
    "pad":     ("Equipment", "usesConsumable"),
}
ATTR_TAB = ("api_", "smcc_", "lactose_", "starch_", "tbl_", "fct_", "dissolution", "impurit", "resodual", "batch_yield")


class Store:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path); self.db.executescript(SCHEMA)

    def load(self, entities, edges):
        self.db.executemany("INSERT OR IGNORE INTO entity VALUES (?,?,?,?)", entities)
        self.db.executemany("INSERT INTO edge VALUES (?,?,?,?,?)", edges); self.db.commit()

    # Q1: context of a record at its time (all outgoing typed edges)
    def context(self, rid):
        return self.db.execute("SELECT rel, dst FROM edge WHERE src=?", (rid,)).fetchall()

    # Q2: forward containment, all records that used an entity within [t0, t1)
    def containment(self, ent, t0=-1e18, t1=1e18):
        return [r[0] for r in self.db.execute("SELECT src FROM edge WHERE dst=? AND t_from>=? AND t_from<?", (ent, t0, t1))]

    # Q3: backward trace, all upstream entities of a record (recursive, typed traversal)
    def backward(self, rid, depth=3):
        q = """WITH RECURSIVE up(n, d) AS (SELECT ?, 0 UNION SELECT e.dst, up.d+1 FROM edge e JOIN up ON e.src=up.n WHERE up.d<?)
               SELECT DISTINCT n FROM up WHERE d>0"""
        return [r[0] for r in self.db.execute(q, (rid, depth))]

    # Q4: evidence set of a tracing query: gauged descendants of every upstream entity of the trigger records within a window
    def evidence(self, trigger_ids, t0, t1):
        ents = set()
        for r in trigger_ids:
            ents.update(self.backward(r, 1))
        q = ("SELECT e.dst, e.src FROM edge e JOIN entity p ON p.id=e.src WHERE e.dst IN (%s) AND e.t_from>=? AND e.t_from<? "
             "AND json_extract(p.attrs,'$.gauged')=1" % ",".join("?" * len(ents)))
        return self.db.execute(q, (*ents, t0, t1)).fetchall()


# ----------------------------------------------------------------------------- ingest
def ingest_spin(L, lot_labels=None, rep=1):
    lot = L["lot"] if lot_labels is None else lot_labels
    N = len(L["t"]); rng = np.random.default_rng(0); gauged = rng.random(N) < 0.2
    ents, edges = [], []
    for k in range(rep):
        off = k * (float(L["t"][-1]) + 1.0); px = "r%d:" % k if rep > 1 else ""
        for i in range(N):
            pid = "%spart:%d" % (px, i); t = float(L["t"][i]) + off
            ents.append((pid, MAP_SPIN["part"][0], "MES", json.dumps({"serial": "PV6-%05d" % i, "gauged": int(gauged[i])})))
            for f, (cls, rel) in MAP_SPIN.items():
                if rel is None:
                    continue
                v = int(lot[i]) if f == "lot" else int(L[f][i])
                tgt = "%s%s:%d" % (px, f, v)
                ents.append((tgt, cls, "SAP" if f in ("lot", "lub") else ("PLM" if f == "rev" else "MES"), "{}"))
                edges.append((pid, rel, tgt, t, t + 15.0))
    return ents, edges


def ingest_tab():
    L = pd.read_csv(HERE / "pharma" / "data" / "Laboratory.csv", sep=None, engine="python")
    ents, edges = [], []
    attrs = [c for c in L.columns if c.startswith(ATTR_TAB) and not c.endswith("_batch")]
    for i, r in L.iterrows():
        bid = "batch:%s" % r["batch"]
        ents.append((bid, "OperationsRecord", "LIMS", json.dumps({"gauged": 1, **{c: str(r[c]).strip() for c in attrs}})))
        for f, (cls, rel) in MAP_TAB.items():
            if rel is None:
                continue
            tgt = "%s:%s" % (f, r[f]); ents.append((tgt, cls, "ERP", "{}")); edges.append((bid, rel, tgt, float(i), float(i) + 1))
    return ents, edges, len(attrs) + len(MAP_TAB) - 1


def ingest_cmp():
    sys.path.insert(0, str(HERE / "cmp")); import cmp_release as C
    D = C.load(); ents, edges = [], []
    for i in range(D["N"]):
        wid = "wafer:%d" % i; ents.append((wid, "OperationsRecord", "MES", json.dumps({"gauged": 1})))
        for f, (cls, rel) in MAP_CMP.items():
            if rel is None:
                continue
            tgt = "%s:%d" % (f, int(D[f][i])); ents.append((tgt, cls, "MES", "{}")); edges.append((wid, rel, tgt, float(i), float(i) + 1))
    return ents, edges, len(MAP_CMP) - 1


# ----------------------------------------------------------------------------- AAS export (V3 metamodel) and validation
def aas_env(store, cls=("MaterialLot", "Equipment")):
    shells, subs = [], []
    rows = store.db.execute("SELECT id, cls, source FROM entity WHERE cls IN (%s)" % ",".join("?" * len(cls)), cls).fetchall()
    for eid, c, src in rows:
        t = store.db.execute("SELECT COUNT(*), MIN(t_from), MAX(t_to) FROM edge WHERE dst=?", (eid,)).fetchone()
        safe = "".join(ch if ch.isalnum() else "_" for ch in eid)
        sm_id = "urn:example:genealogy:sm:%s" % safe
        shells.append({"modelType": "AssetAdministrationShell", "id": "urn:example:genealogy:aas:%s" % safe, "idShort": "AAS_" + safe,
                       "assetInformation": {"assetKind": "Instance", "globalAssetId": "urn:example:genealogy:asset:%s" % safe},
                       "submodels": [{"type": "ModelReference", "keys": [{"type": "Submodel", "value": sm_id}]}]})
        subs.append({"modelType": "Submodel", "id": sm_id, "idShort": "Traceability",
                     "semanticId": {"type": "ExternalReference", "keys": [{"type": "GlobalReference", "value": "urn:example:genealogy:semantic:Traceability:1:0"}]},
                     "submodelElements": [
                         {"modelType": "Property", "idShort": "EntityId", "valueType": "xs:string", "value": eid},
                         {"modelType": "Property", "idShort": "Isa95Class", "valueType": "xs:string", "value": c},
                         {"modelType": "Property", "idShort": "SourceSystem", "valueType": "xs:string", "value": src},
                         {"modelType": "Property", "idShort": "ConsumingRecords", "valueType": "xs:int", "value": str(t[0])},
                         {"modelType": "SubmodelElementCollection", "idShort": "Validity", "value": [
                             {"modelType": "Property", "idShort": "From", "valueType": "xs:double", "value": repr(float(t[1]))},
                             {"modelType": "Property", "idShort": "To", "valueType": "xs:double", "value": repr(float(t[2]))}]}]})
    return {"assetAdministrationShells": shells, "submodels": subs}


def validate(env):
    import jsonschema
    schema = json.load(open(os.environ.get("AAS_SCHEMA", os.path.expanduser("~/aas_schema/aas.json"))))
    v = jsonschema.Draft201909Validator(schema); errs = list(v.iter_errors(env))
    return dict(n_shells=len(env["assetAdministrationShells"]), n_submodels=len(env["submodels"]), n_errors=len(errs),
                first_errors=[e.message[:200] for e in errs[:3]], schema_title=schema.get("title"))


# ----------------------------------------------------------------------------- latency
def lat(fn, args_list):
    ts = []
    for a in args_list:
        t0 = time.perf_counter(); fn(*a); ts.append(1e3 * (time.perf_counter() - t0))
    return dict(median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)), n=len(ts))


def bench(store, recs, ents_sample, t_span, rng, n=1000):
    r = [recs[k] for k in rng.integers(0, len(recs), n)]; e = [ents_sample[k] for k in rng.integers(0, len(ents_sample), n)]
    t0 = rng.uniform(0, t_span * 0.8, n)
    return {"Q1_context": lat(store.context, [(x,) for x in r]),
            "Q2_containment": lat(store.containment, [(x, a, a + 0.2 * t_span) for x, a in zip(e, t0)]),
            "Q3_backward": lat(store.backward, [(x,) for x in r]),
            "Q4_evidence": lat(store.evidence, [([x], a, a + 0.1 * t_span) for x, a in zip(r[:300], t0[:300])])}


def build(name, ents, edges):
    s = Store(); t0 = time.perf_counter(); s.load(ents, edges); dt = time.perf_counter() - t0
    n_ent = s.db.execute("SELECT COUNT(*) FROM entity").fetchone()[0]; n_edge = s.db.execute("SELECT COUNT(*) FROM edge").fetchone()[0]
    cls = dict(s.db.execute("SELECT cls, COUNT(*) FROM entity GROUP BY cls").fetchall())
    return s, dict(name=name, ingest_s=dt, entities=n_ent, edges=n_edge, classes=cls)


# ----------------------------------------------------------------------------- end-to-end containment with resolved links
def containment_quality(lab, true, nl):
    """Per lot: forward-containment set from resolved part-level labels vs the true set."""
    prec, rec, missed, wrong = [], [], 0, 0
    for l in range(nl):
        T_ = set(np.where(true == l)[0]); P_ = set(np.where(lab == l)[0])
        if not T_:
            continue
        tp = len(T_ & P_); prec.append(tp / len(P_) if P_ else 0.0); rec.append(tp / len(T_)); missed += len(T_ - P_); wrong += len(P_ - T_)
    return dict(precision=100 * float(np.mean(prec)), recall=100 * float(np.mean(rec)), missed_parts=missed, wrong_parts=wrong,
                min_recall=100 * float(np.min(rec)))


def e2e(L, cond, seed):
    import linkage as LK, linkage_amb as LA, linkage9 as L9, linkage_ret as LRt
    rng = np.random.default_rng(seed); t0 = time.perf_counter()
    if cond == "orig_p0.3":
        lots, mes = LK.build_records(L, 0.3, rng); true = L["lot"]
    else:
        lots, mes, true = LA.spin_records(L, rng, 0.05, 0.05, 0.05)
    G = LK.comparison(lots, mes); fsk, llr = LK.link_fs(G); est = L9.order_from_records(lots, mes)
    ret = LRt.link_genealogy_ret(est, mes, llr, return_pen=float(os.environ.get("PSI_R", "18"))); t_link = time.perf_counter() - t0; out = {"link_s": t_link}
    nl = len(L["lots"])
    for meth, pred in (("fs", fsk), ("ret", ret)):
        lab = LA.part_labels(mes, pred); arr = np.array([lab[LK.serial(i)] for i in range(len(L["t"]))])
        t1 = time.perf_counter(); s, _ = build("e2e", *ingest_spin(L, arr)); t_load = time.perf_counter() - t1
        t2 = time.perf_counter(); got = {l: s.containment("lot:%d" % l) for l in range(nl)}; t_q = time.perf_counter() - t2
        lab_store = np.full(len(L["t"]), -1)
        for l, ids in got.items():
            for pid in ids:
                lab_store[int(pid.split(":")[1])] = l
        q = containment_quality(lab_store, np.asarray(true), nl); q.update(load_s=t_load, all_containment_queries_s=t_q)
        out[meth] = q
    return out


if __name__ == "__main__":
    import twin_ops as T
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(2323); res = {}
    L = T.load_line()
    s, info = build("spinning", *ingest_spin(L)); recs = ["part:%d" % i for i in range(len(L["t"]))]
    lots = ["lot:%d" % l for l in range(len(L["lots"]))]
    info["mapped_fields"] = len(MAP_SPIN) - 1; info["latency"] = bench(s, recs, lots, float(L["t"][-1]), rng)
    env = aas_env(s); info["aas"] = validate(env); json.dump(env, open(OUT / "C23_aas_spinning.json", "w")); res["spinning"] = info
    e, d, nm = ingest_tab(); s, info = build("tablets", e, d); info["mapped_fields"] = nm
    info["latency"] = bench(s, ["batch:%d" % b for b in range(1, 1006)], [x[0] for x in e if x[0].startswith("api_batch")], 1005.0, rng)
    env = aas_env(s); info["aas"] = validate(env); res["tablets"] = info
    e, d, nm = ingest_cmp(); s, info = build("cmp", e, d); info["mapped_fields"] = nm
    info["latency"] = bench(s, ["wafer:%d" % i for i in range(2000)], [x[0] for x in e if x[0].startswith("dresser")], 2433.0, rng)
    env = aas_env(s); info["aas"] = validate(env); res["cmp"] = info
    s, info = build("spinning_x10", *ingest_spin(L, rep=10))
    recs10 = ["r%d:part:%d" % (k, i) for k in range(10) for i in range(0, len(L["t"]), 7)]
    lots10 = ["r%d:lot:%d" % (k, l) for k in range(10) for l in range(len(L["lots"]))]
    info["latency"] = bench(s, recs10, lots10, 10 * float(L["t"][-1]), rng); res["spinning_x10"] = info
    res["e2e"] = {"%s_s%d" % (c, sd): e2e(L, c, sd) for c in ("orig_p0.3", "RX") for sd in (2121, 2122, 2123)}
    json.dump(res, open(OUT / ("C23_store_psi%s.json" % os.environ.get("PSI_R", "18")), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:5000])
