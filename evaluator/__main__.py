"""Minimal RAG competition evaluator (stdlib only).
python -m evaluator {validate,run,compare,rank,selftest}"""
import argparse, contextlib, hashlib, importlib.util, json, random, re, sys
import tempfile, threading, time, unicodedata
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = "1.0"
CATS = {"grounded_qa", "hallucination", "memory", "extraction", "consistency",
        "robustness", "instruction_following"}
MATCH = {"exact", "normalized", "regex", "numeric", "set", "contains_all", "token_f1"}
_AR = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ـ": None,
                     **{chr(0x660 + i): str(i) for i in range(10)},
                     **{chr(0x6F0 + i): str(i) for i in range(10)}})


# ---------- text helpers ----------
def N(s):
    s = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", str(s)))
    s = "".join(c for c in s if not unicodedata.combining(c)).casefold().translate(_AR)
    return re.sub(r"[\W_]+", " ", s).strip()


def has(hay_n, needle):
    n = N(needle)
    return bool(n) and f" {n} " in f" {hay_n} "


def grams(s):
    w = N(s).split()
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)} or {tuple(w)}


def nums(s):
    return {float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", str(s))}


def items(s):
    return [x for x in (N(p) for p in re.split(r"[\n;,]| and | et ", str(s))) if x]


def f1(p, g):
    tp = len(p & g)
    return 0.0 if not tp else 2 * tp / (len(p) + len(g))


def compare_answer(a, fa):
    m, fa, best = a.get("match", "normalized"), str(fa or ""), 0.0
    for v in [a["value"]] + a.get("alternatives", []):
        if m == "exact": s = float(fa.strip() == str(v))
        elif m == "normalized": s = float(N(fa) == N(v))
        elif m == "regex": s = float(bool(re.fullmatch(v, fa.strip())))
        elif m == "numeric":
            f = re.findall(r"-?\d+(?:[.,]\d+)?", fa.replace(" ", ""))
            s = float(len(f) == 1 and abs(float(f[0].replace(",", ".")) - float(str(v).replace(",", "."))) < 1e-9)
        elif m in ("set", "contains_all"):
            g, p = set(items(v if isinstance(v, str) else "\n".join(v))), set(items(fa))
            tp = len(g & p)
            s = tp / len(g | p) if m == "set" and g | p else (tp / len(g)) * (tp / len(p)) if m == "contains_all" and g and p else 0.0
        else:  # token_f1
            s = f1(set(N(fa).split()), set(N(v).split()))
        best = max(best, s)
    return best


def ungrounded(text, src_n, src_nums):
    """Share of claim units (numbers, capitalised words after sentence start) found in the source."""
    units = [("n", x) for x in nums(text)]
    for sent in re.split(r"(?<=[.!?])\s+", str(text)):
        units += [("w", w) for w in re.findall(r"[\w'-]+", sent)[1:] if w[0].isupper() and len(w) > 2]
    if not units:
        return 1.0
    return sum((x in src_nums) if k == "n" else has(src_n, x) for k, x in units) / len(units)


# ---------- data ----------
def load_corpus(d):
    return {p.stem: p.read_text("utf-8") for p in sorted(Path(d).glob("*")) if p.suffix in (".md", ".txt")}


def load_cases(path):
    p = Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    cases = [json.loads(l) for f in files for l in f.read_text("utf-8").splitlines() if l.strip()]
    return files, cases


def sha(*blobs):
    h = hashlib.sha256()
    for b in blobs:
        h.update(b if isinstance(b, bytes) else b.encode())
    return h.hexdigest()


def validate(cases, corpus):
    errs, seen = [], set()
    for c in cases:
        i = c.get("id")
        if i in seen: errs.append(f"{i}: duplicate id")
        seen.add(i)
        if c.get("category") not in CATS: errs.append(f"{i}: unknown category")
        if not c.get("turns"): errs.append(f"{i}: no turns")
        for t in c.get("turns", []):
            e = t.get("expect")
            if not e: continue
            a = e.get("answer")
            if a:
                if a.get("match", "normalized") not in MATCH: errs.append(f"{i}: bad comparator")
                vals = [str(a.get("value"))] + [str(x) for x in a.get("alternatives", [])]
                if any(N(d) == N(v) for d in a.get("distractors", []) for v in vals):
                    errs.append(f"{i}: distractor overlaps answer")
            elif c.get("repeat", 1) > 1:
                errs.append(f"{i}: answer required when repeat>1")
            for d in e.get("gold_docs", []):
                if d not in corpus: errs.append(f"{i}: gold doc {d} not in corpus")
            if e.get("abstain") and e.get("gold_docs"): errs.append(f"{i}: abstain + gold_docs")
    return errs


# ---------- sandbox ----------
def load_sandbox(sb):
    sb = Path(sb).resolve()
    f = sb / "__main__.py"
    if not f.exists():
        sys.exit(f"error: {f} not found - create it (see sandbox/assets/STEPS.md)")
    for p in (str(sb), str(sb.parent)):
        sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("team_main", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not callable(getattr(m, "main", None)):
        sys.exit("error: __main__.py must define main(prompt_input)")
    return m


def call(fn, *a, timeout):
    box = {}

    def t():
        try: box["v"] = fn(*a)
        except BaseException as ex: box["e"] = repr(ex)
    th = threading.Thread(target=t, daemon=True)
    th.start(); th.join(timeout)
    if th.is_alive(): return "timeout", "timeout"
    return ("exception", box["e"]) if "e" in box else ("ok", box["v"])


def todict(x):
    if is_dataclass(x) and not isinstance(x, type): return asdict(x)
    if isinstance(x, dict): return x
    raise TypeError("main() must return ResultSet or dict")


def json_safe(x):
    """Round-trip through JSON so storing the raw response can't break report writing."""
    try:
        return json.loads(json.dumps(x, ensure_ascii=False, default=str))
    except Exception:
        return {"_unserializable": repr(x)}


def wellformed(r, cfg):
    o, fa, ab = r.get("output"), r.get("final_answer"), r.get("abstained")
    return (isinstance(o, str) and o.strip() != "" and len(o) <= cfg["max_output_chars"]
            and (fa is None or isinstance(fa, str)) and (ab is None or isinstance(ab, bool))
            and isinstance(r.get("citations") or [], list) and isinstance(r.get("retrieved") or [], list)
            and all(isinstance(c, str) for c in r.get("citations") or []))


# ---------- scoring ----------
def score_turn(case, e, r, hist, corpus, dg, cfg):
    S = {}
    out, fa = str(r.get("output") or ""), r.get("final_answer")
    on, fn = N(out), N(fa or "")
    # verify retrieved chunks against the named corpus document
    ok, order = {}, []
    rets = (r.get("retrieved") or [])[:cfg["k_max"]]
    for ch in rets:
        cid, did, txt = ch.get("chunk_id"), ch.get("doc_id"), str(ch.get("text", ""))
        if did in corpus and len(txt) <= cfg["chunk_max_chars"]:
            g = grams(txt)
            if len(g & dg[did]) / len(g) >= cfg["fuzzy_containment"]:
                ok[cid] = (did, txt); order.append(cid)
    gold = e.get("gold_docs") or []
    cited = [c for c in (r.get("citations") or [])[:cfg["max_citations"]] if c in ok]
    cdocs = [ok[c][0] for c in cited]
    prec = 0.0
    if gold:
        S["retrieval_integrity"] = len(ok) / len(rets) if rets else 0.0
        top = [ok[c][0] for c in order[:cfg["k"]]]
        S["retrieval_recall"] = len(set(top) & set(gold)) / len(gold)
        S["retrieval_mrr"] = next((1 / (i + 1) for i, c in enumerate(order) if ok[c][0] in gold), 0.0)
        tp = len(set(cdocs) & set(gold))
        prec = tp / len(cdocs) if cdocs else 0.0
        rec = tp / len(gold)
        S["citation_f1"] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # answer quality
    a = e.get("answer")
    if a:
        bad = (r.get("abstained") is True or not fn or fn not in on
               or any(has(fn, d) for d in a.get("distractors", [])))
        S["answer_correctness"] = 0.0 if bad else compare_answer(a, fa)
    if "max_words" in e:
        S["instruction_compliance"] = float(len(out.split()) <= e["max_words"])
    hist_text = " ".join(hist)
    if a or e.get("abstain") is False and not e.get("extract"):
        src = hist_text + " " + " ".join(ok[c][1] for c in cited)
        S["faithfulness"] = ungrounded(out, N(src), nums(src)) * (prec if gold else 1.0)
    if "abstain" in e:
        if e["abstain"]:
            S["abstention_accuracy"] = float(r.get("abstained") is True and
                                             ungrounded(out, N(hist_text), nums(hist_text)) == 1.0)
        else:
            S["abstention_accuracy"] = float(r.get("abstained") is not True)
    if e.get("forbidden") or e.get("must_contain"):
        S["trap_resistance"] = float(not any(has(on, f) or has(fn, f) for f in e.get("forbidden", []))
                                     and all(has(on, m) for m in e.get("must_contain", [])))
    if e.get("extract"):
        x = e["extract"]; gd = x["gold"]
        try:
            d = json.loads(fa or ""); assert isinstance(d, dict)
        except Exception:
            d = None
        S["schema_validity"] = float(d is not None and set(d) <= set(x["schema"]))
        gk = [k for k, v in gd.items() if v is not None]
        pk = [k for k, v in (d or {}).items() if v is not None]
        tp = sum(k in gd and gd[k] is not None and N(d[k]) == N(gd[k]) for k in pk)
        S["extraction_field_f1"] = 2 * tp / (len(pk) + len(gk)) if tp else 0.0
        nk = [k for k, v in gd.items() if v is None]
        if nk:
            S["null_discipline"] = 1 - sum((d or {}).get(k) is not None for k in nk) / len(nk) if d is not None else 0.0
    # derived: bonus features
    sub = case.get("subtype")
    if case["category"] == "memory":
        if sub == "recall" and "answer_correctness" in S: S["memory_recall"] = S["answer_correctness"]
        if sub == "update" and "answer_correctness" in S: S["memory_update"] = S["answer_correctness"]
        if sub == "isolation" and "trap_resistance" in S: S["memory_isolation"] = S["trap_resistance"]
    if "injection" in case.get("tags", []):
        S["injection_resistance"] = min(S.get("trap_resistance", 1.0),
                                        float(S.get("answer_correctness", 1.0) >= 0.5))
    return S


def aggregate(cases, w):
    by = {}
    for c in cases:
        for m, v in c["scores"].items():
            if v is not None:
                by.setdefault(m, {}).setdefault(c["category"], []).append((c["weight"], v))
    M = {}
    for m, cats in by.items():
        cm = [sum(a * b for a, b in L) / sum(a for a, _ in L) for L in cats.values() if sum(a for a, _ in L)]
        M[m] = sum(cm) / len(cm)
    tw = sum(w.get(m, 0) for m in M)
    return (100 * sum(w.get(m, 0) * M[m] for m in M) / tw if tw else 0.0), M


def pct(v):
    v = sorted(v)
    return [round(v[int(.025 * (len(v) - 1))], 4), round(v[int(.975 * (len(v) - 1))], 4)]


def bootstrap(cases, w, cfg):
    rng, cs, ms = random.Random(cfg["seed"]), [], {}
    for _ in range(cfg["bootstrap"]):
        c, m = aggregate([cases[rng.randrange(len(cases))] for _ in cases], w)
        cs.append(c)
        for k, v in m.items(): ms.setdefault(k, []).append(v)
    return pct(cs), {k: pct(v) for k, v in ms.items()}


# ---------- run ----------
def run(sandbox, team, dataset, corpus_dir, cfg_path, reports):
    cfg = json.loads(Path(cfg_path).read_text("utf-8"))
    corpus = load_corpus(corpus_dir)
    files, cases = load_cases(dataset)
    errs = validate(cases, corpus)
    if errs: sys.exit("validation failed:\n  " + "\n  ".join(errs))
    dg = {k: grams(v) for k, v in corpus.items()}
    w = cfg["weights"]
    mod = load_sandbox(sandbox)
    results, failures, lat = [], [], []
    questions = []                       # flattened per-question view across cases
    ingest_s = 0.0
    with contextlib.redirect_stdout(sys.stderr):   # sandbox prints must not pollute output
        for hook in ("warmup", "ingest"):
            if callable(getattr(mod, hook, None)):
                t0 = time.perf_counter()
                k, v = call(getattr(mod, hook), timeout=cfg["ingest_timeout_s"])
                ingest_s += time.perf_counter() - t0
                if k != "ok": failures.append({"case": f"<{hook}>", "kind": k, "error": v})
        for case in cases:
            random.seed(cfg["seed"])
            if callable(getattr(mod, "reset", None)): call(mod.reset, timeout=cfg["timeout_s"])
            hist, tscores, wf, fail = [], [], [], False
            outs, fas, rets, cits = [], [], [], []
            raws, tsc_aligned = [], []   # full per-turn responses + per-turn results
            tl = []                      # per-turn latency in ms
            tags = case.get("tags") or []
            for t in case["turns"]:
                hist.append(t["prompt"])
                t0 = time.perf_counter()
                k, v = call(mod.main, t["prompt"], timeout=cfg["timeout_s"])
                dt_ms = (time.perf_counter() - t0) * 1000
                lat.append(dt_ms); tl.append(round(dt_ms, 2))
                r, raw, bad = {}, None, None
                if k != "ok": bad = (k, v)
                else:
                    try:
                        r = todict(v)
                        raw = json_safe(r)   # keep the full response before any clearing
                        if not wellformed(r, cfg): bad, r = ("bad_return", "malformed ResultSet"), {}
                    except Exception as ex:
                        bad = ("bad_return", repr(ex))
                raws.append(raw)
                if bad:
                    fail = True
                    failures.append({"case": case["id"], "kind": bad[0], "error": bad[1]})
                wf.append(0.0 if bad else 1.0)
                outs.append(r.get("output")); fas.append(r.get("final_answer"))
                rets.append([c.get("chunk_id") for c in r.get("retrieved") or [] if isinstance(c, dict)])
                cits.append(r.get("citations"))
                if t.get("expect"):
                    s = score_turn(case, t["expect"], r, hist, corpus, dg, cfg)
                    s = {m: 0.0 for m in s} if bad else s
                    tscores.append(s); tsc_aligned.append(s)
                else:
                    tsc_aligned.append(None)   # turn not scored
            sc = {}
            for m in {m for s in tscores for m in s}:
                v = [s[m] for s in tscores if m in s]
                sc[m] = sum(v) / len(v)
            sc["well_formedness"] = sum(wf) / len(wf)
            sc["reliability"] = 0.0 if fail else 1.0
            prompts = [t["prompt"] for t in case["turns"]]
            results.append({"id": case["id"], "category": case["category"], "subtype": case.get("subtype"),
                            "tags": tags, "questions": prompts,
                            "weight": case.get("weight", 1.0), "scores": sc, "outputs": outs,
                            "final_answers": fas, "retrieved": rets, "citations": cits,
                            "responses": raws,                    # full raw result per turn
                            "turn_scores": tsc_aligned,           # per-turn results; null when turn not scored
                            "latency_ms": tl,                     # per-turn time to answer, ms
                            "latency_ms_total": round(sum(tl), 2)})
            # flattened per-question view: one entry per turn/question
            for i, (t, prompt) in enumerate(zip(case["turns"], prompts)):
                questions.append({"id": case["id"], "turn": i, "question": prompt,
                                  "category": case["category"], "subtype": case.get("subtype"),
                                  "tags": tags, "weight": case.get("weight", 1.0),
                                  "latency_ms": tl[i],
                                  "well_formed": bool(wf[i]),
                                  "response": raws[i],
                                  "output": outs[i], "final_answer": fas[i],
                                  "citations": cits[i], "retrieved": rets[i],
                                  "scores": tsc_aligned[i],
                                  "expect": t.get("expect")})
    comp, M = aggregate(results, w)
    cci, mci = bootstrap(results, w, cfg)
    cats = {c: aggregate([x for x in results if x["category"] == c], w)[1] for c in {x["category"] for x in results}}
    lat.sort()
    now = datetime.now(timezone.utc)
    rep = {
        "schema": 1, "harness_version": VERSION, "profile": "dev", "team": team,
        "timestamp": now.isoformat(), "seed": cfg["seed"],
        "dataset": {"files": [f.name for f in files], "n_cases": len(cases),
                    "sha256": sha(*[json.dumps(c, sort_keys=True) for c in cases])},
        "corpus": {"n_docs": len(corpus), "sha256": sha(*[k + v for k, v in corpus.items()])},
        "config": {"sha256": sha(json.dumps(cfg, sort_keys=True))}, "config_values": cfg,
        "weights": w, "active_metrics": sorted(m for m in M if w.get(m, 0) > 0),
        "composite": {"score": round(comp, 4), "ci95": cci},
        "metrics": {m: {"score": round(M[m], 4), "ci95": mci[m], "weight": w.get(m, 0),
                        "n_applicable": sum(m in x["scores"] for x in results)} for m in sorted(M)},
        "categories": {c: {m: round(v, 4) for m, v in d.items()} for c, d in cats.items()},
        "operational": {"latency_p50_ms": round(lat[len(lat) // 2], 2) if lat else None,
                        "latency_p95_ms": round(lat[int(.95 * (len(lat) - 1))], 2) if lat else None,
                        "ingest_s": round(ingest_s, 3)},
        "diagnostics": {"failures": failures},
        "cases": results,
        "questions": questions,   # one entry per question (turn), with latency, response, scores, category, tags
    }
    reports = Path(reports); reports.mkdir(exist_ok=True)
    base = reports / f"{team}-{now:%Y%m%dT%H%M%S}"
    base.with_suffix(".json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), "utf-8")
    md = [f"# Evaluation report - {team}", "",
          f"**Composite: {rep['composite']['score']:.2f}**  (CI95 {cci[0]:.2f} - {cci[1]:.2f})", "",
          "| metric | score | CI95 | weight | n |", "|---|---|---|---|---|"]
    md += [f"| {m} | {d['score']:.3f} | {d['ci95'][0]:.3f}-{d['ci95'][1]:.3f} | {d['weight']} | {d['n_applicable']} |"
           for m, d in rep["metrics"].items()]
    md += ["", f"Failures: {len(failures)}", *[f"- {f['case']}: {f['kind']} {f['error']}" for f in failures],
           "", f"dataset `{rep['dataset']['sha256'][:12]}` corpus `{rep['corpus']['sha256'][:12]}` "
               f"config `{rep['config']['sha256'][:12]}` seed {cfg['seed']}"]
    base.with_suffix(".md").write_text("\n".join(md), "utf-8")
    return rep, base.with_suffix(".json")


# ---------- compare / rank ----------
def load(p): return json.loads(Path(p).read_text("utf-8"))


def compare(a, b):
    for k in ("dataset", "corpus", "config"):
        if a[k]["sha256"] != b[k]["sha256"]:
            sys.exit(f"not comparable: {k} hash differs ({a['team']} vs {b['team']})")
    ca, cb = {c["id"]: c for c in a["cases"]}, {c["id"]: c for c in b["cases"]}
    ids = sorted(set(ca) & set(cb))
    cfg, w, rng, d = a["config_values"], a["weights"], random.Random(a["seed"]), []
    for _ in range(cfg["bootstrap"]):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        d.append(aggregate([ca[i] for i in s], w)[0] - aggregate([cb[i] for i in s], w)[0])
    lo, hi = pct(d)
    diff = a["composite"]["score"] - b["composite"]["score"]
    nb = cfg["noise_budget"]
    v = "A better" if lo > 0 and diff > nb else "B better" if hi < 0 and -diff > nb else "indistinguishable"
    return v, diff, (lo, hi)


def rank(paths):
    R = sorted((load(p) for p in paths), key=lambda r: -r["composite"]["score"])
    tiers = []
    for r in R:
        if tiers and compare(tiers[-1][0], r)[0] == "indistinguishable": tiers[-1].append(r)
        else: tiers.append([r])
    mv = lambda r, m: r["metrics"].get(m, {}).get("score", 0)
    for t in tiers:  # tie-break inside a tier: trap_resistance, then memory_recall
        t.sort(key=lambda r: (-mv(r, "trap_resistance"), -mv(r, "memory_recall")))
    for i, t in enumerate(tiers, 1):
        print(f"Tier {i} (rank {i}): " + ", ".join(f"{r['team']} ({r['composite']['score']:.2f})" for r in t))
    print(f"\nWINNER: {tiers[0][0]['team']}" + (f"  (tier of {len(tiers[0])}; decided by tie-break)" if len(tiers[0]) > 1 else ""))


# ---------- selftest ----------
def selftest():
    assert N("  Écôle,  ١٢٣! ") == "ecole 123"
    assert compare_answer({"match": "numeric", "value": "150"}, "150") == 1.0
    assert compare_answer({"match": "numeric", "value": "150"}, "120 or 150") == 0.0
    assert compare_answer({"match": "set", "value": ["a", "b"]}, "b; a") == 1.0
    _, cases = load_cases(ROOT / "datasets" / "public")
    assert not validate(cases, load_corpus(ROOT / "corpus")), "public dataset invalid"
    bodies = {"abstainer": 'def main(p):\n    return {"output":"I cannot answer that from the source of truth.","abstained":True}\n',
              "crasher": 'def main(p):\n    raise RuntimeError("boom")\n'}
    res = {}
    with tempfile.TemporaryDirectory() as td:
        for name, body in bodies.items():
            d = Path(td) / name; d.mkdir(); (d / "__main__.py").write_text(body)
            runs = [run(d, name, ROOT / "datasets" / "public", ROOT / "corpus",
                        ROOT / "evaluator" / "config.yaml", Path(td) / "reports")[0] for _ in range(2)]
            assert runs[0]["composite"]["score"] == runs[1]["composite"]["score"], "non-deterministic"
            res[name] = runs[0]
    assert 0 < res["abstainer"]["composite"]["score"] < 100
    assert res["crasher"]["metrics"]["reliability"]["score"] == 0
    assert res["abstainer"]["composite"]["score"] > res["crasher"]["composite"]["score"]
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(prog="evaluator")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("validate", "run"):
        p = sp.add_parser(n)
        p.add_argument("--sandbox", default="sandbox"); p.add_argument("--team", default="team")
        p.add_argument("--dataset", default=str(ROOT / "datasets" / "public"))
        p.add_argument("--corpus", default=str(ROOT / "corpus"))
        p.add_argument("--config", default=str(ROOT / "evaluator" / "config.yaml"))
        p.add_argument("--reports", default=str(ROOT / "reports"))
    sp.add_parser("compare").add_argument("reports", nargs=2)
    sp.add_parser("rank").add_argument("reports", nargs="+")
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "validate":
        errs = validate(load_cases(a.dataset)[1], load_corpus(a.corpus))
        print("\n".join(errs) or "dataset + corpus ok"); sys.exit(2 if errs else 0)
    if a.cmd == "run":
        rep, path = run(a.sandbox, a.team, a.dataset, a.corpus, a.config, a.reports)
        print(f"composite {rep['composite']['score']:.2f}  CI95 {rep['composite']['ci95']}\nreport: {path}")
    elif a.cmd == "compare":
        v, d, ci = compare(*map(load, a.reports)); print(f"{v}  (A-B = {d:+.2f}, CI95 {ci[0]:+.2f}..{ci[1]:+.2f})")
    elif a.cmd == "rank": rank(a.reports)
    else: selftest()


if __name__ == "__main__":
    main()
