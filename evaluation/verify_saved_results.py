"""CPU-only verification of archived results. No network, model loading or inference."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
LABELS = ["KEPT_SAFE", "CHANGED_WITH_PERMISSION", "BROKEN_PROMISE", "QUIETLY_DELETED", "NOT_ENOUGH_INFO"]


def jsonl(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def strict(s):
    try:
        x = json.loads(s.strip())
        return x if isinstance(x, dict) and isinstance(x.get("items"), list) else None
    except (ValueError, TypeError, AttributeError):
        return None


def recover(s):
    x = strict(s)
    if x is not None:
        return x
    for i, ch in enumerate(s):
        if ch == "{":
            try:
                x, _ = json.JSONDecoder().raw_decode(s[i:])
                if isinstance(x, dict) and isinstance(x.get("items"), list):
                    return x
            except ValueError:
                pass
    return None


def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold().strip()
    s = re.sub(r"^\s*(?:[-*•]\s*|\d+[.)]\s*)", "", s)
    return " ".join(re.findall(r"\w+(?:[.,]\d+)?|[%±+<>=/×°-]", s))


def sections(s):
    patterns = [r"(?im)^\s*(?:\d+\.\s*)?DAY\s*1\s+CLIENT\s+WISHLIST[^\n]*",
                r"(?im)^\s*(?:\d+\.\s*)?DATED\s+MEETING\s+NOTES[^\n]*",
                r"(?im)^\s*(?:\d+\.\s*)?LATEST\s+FLOOR\s+PLAN\s+SCHEDULE[^\n]*"]
    m = [re.search(p, s) for p in patterns]
    return dict(wishlist=s[m[0].end():m[1].start()], notes=s[m[1].end():m[2].start()], plan=s[m[2].end():])


def pct(a, b):
    return round(100 * a / b, 2) if b else None


def verify_specialist():
    folder = ROOT / "evaluation_v2"
    report = json.loads((folder / "benchmark_results.json").read_text())
    rows = jsonl(folder / "evaluated_test.jsonl")
    output = {}
    detailed = {}
    for tag, expected in report["metrics"].items():
        predictions = {r["case_id"]: r for r in jsonl(folder / f"{tag}_predictions.jsonl")}
        n = collections.Counter()
        gold_all, pred_all, detail = [], [], {}
        for row in rows:
            rr = predictions[row["case_id"]]
            raw = rr["prediction_raw"]
            obj = recover(raw)
            n["strict"] += strict(raw) is not None
            n["parsed"] += obj is not None
            n["cap"] += rr["cap_hit"]
            groups = collections.defaultdict(list)
            for item in obj["items"] if obj else []:
                if isinstance(item, dict):
                    groups[norm(item.get("requirement", ""))].append(item)
            gold = recover(row["enhanced_completion"])["items"]
            gold_keys = {norm(g["requirement"]) for g in gold}
            n["duplicates"] += sum(max(0, len(v) - 1) for v in groups.values())
            n["extras"] += sum(len(v) for k, v in groups.items() if k not in gold_keys)
            sec = sections(row["enhanced_prompt"])
            for g in gold:
                n["gold"] += 1
                key = norm(g["requirement"])
                candidates = groups.get(key, [])
                item = candidates[0] if len(candidates) == 1 else None
                status = item.get("status") if item else None
                if status not in LABELS:
                    status = "UNMATCHED"
                n["matched"] += item is not None
                n["valid_status"] += status in LABELS
                n["correct"] += status == g["status"]
                gold_all.append(g["status"])
                pred_all.append(status)
                detail[(row["case_id"], g["requirement"])] = (g["status"], status, len(candidates))
                ev = item.get("evidence") if item else None
                ev = ev if isinstance(ev, dict) else {}
                gev = g.get("evidence", {})
                gev = gev if isinstance(gev, dict) else {}
                for field in ("wishlist", "notes", "plan"):
                    quote, reference = ev.get(field), gev.get(field)
                    if isinstance(reference, str) and reference.strip():
                        n["slots"] += 1
                        n["grounded_slots"] += isinstance(quote, str) and bool(quote.strip()) and quote in sec[field]
                    if isinstance(quote, str) and quote.strip():
                        n["quotes"] += 1
                        n["grounded"] += quote in sec[field]
        f1s = []
        class_stats = {}
        for label in LABELS:
            tp = sum(a == b == label for a, b in zip(gold_all, pred_all))
            support = gold_all.count(label)
            predicted = pred_all.count(label)
            precision = tp / predicted if predicted else 0
            recall = tp / support if support else 0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
            class_stats[label] = dict(precision=precision, recall=recall, f1=f1, support=support)
            if support:
                f1s.append(f1)
        metrics = dict(cases=len(rows), requirements=n["gold"], strict_json_pct=pct(n["strict"], len(rows)),
                       recoverable_json_pct=pct(n["parsed"], len(rows)), generation_cap_pct=pct(n["cap"], len(rows)),
                       requirement_coverage_pct=pct(n["matched"], n["gold"]), valid_status_coverage_pct=pct(n["valid_status"], n["gold"]),
                       end_to_end_status_accuracy_pct=pct(n["correct"], n["gold"]),
                       conditional_matched_status_accuracy_pct=pct(n["correct"], n["matched"]),
                       macro_f1_pct=round(100 * sum(f1s) / len(f1s), 2),
                       abstention_recall_pct=round(100 * class_stats["NOT_ENOUGH_INFO"]["recall"], 2),
                       quote_grounding_pct=pct(n["grounded"], n["quotes"]),
                       grounded_evidence_slot_coverage_pct=pct(n["grounded_slots"], n["slots"]),
                       emitted_quotes=n["quotes"], expected_evidence_slots=n["slots"],
                       duplicate_predictions=n["duplicates"], extra_predictions=n["extras"])
        assert metrics == expected, (tag, metrics, expected)
        with (folder / f"{tag}_per_class.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                stat = class_stats[row["label"]]
                assert int(float(row["support"])) == stat["support"]
                for field in ("precision", "recall", "f1"):
                    assert abs(float(row[field]) - stat[field]) < 1e-12
        with (folder / f"{tag}_confusion.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                label = row[""]
                for pred in LABELS + ["UNMATCHED"]:
                    assert int(row[pred]) == sum(a == label and b == pred for a, b in zip(gold_all, pred_all))
        with (folder / f"{tag}_requirement_scores.csv").open(newline="", encoding="utf-8") as f:
            archived_rows = list(csv.DictReader(f))
            assert len(archived_rows) == n["gold"]
            for row in archived_rows:
                assert detail[(row["case_id"], row["requirement"])] == (row["expected"], row["predicted"], int(row["match_count"]))
                assert (row["correct"] == "True") == (row["expected"] == row["predicted"])
        detailed[tag] = detail
        output[tag] = dict(recomputed_metrics=metrics, counts=dict(n))
    a, b = detailed["base_prompted"], detailed["brieflock_prompted"]
    keys = [k for k in a if a[k][1] in LABELS and b[k][1] in LABELS]
    output["common_matched"] = dict(requirements=len(keys), base_correct=sum(a[k][0] == a[k][1] for k in keys),
                                    specialist_correct=sum(b[k][0] == b[k][1] for k in keys))
    with (folder / "dataset_review.csv").open(newline="", encoding="utf-8") as f:
        review = list(csv.DictReader(f))
    output["data_review"] = dict(candidates=len(review), accepted=sum(r["accepted"] == "True" for r in review),
                                 flagged_accepted=sum(r["accepted"] == "True" and bool(r["flags"]) for r in review))
    return output


def verify_adaptive_saved_summaries():
    """Check summary arithmetic only; raw adaptive responses were not retained."""
    single = json.loads((ROOT / "adaptive_benchmark/adaptive_eval_sample.json").read_text())
    feedback = json.loads((ROOT / "feedback_improvement/adaptation_before_after.json").read_text())
    summaries = {"adaptive_sample": single["metrics"], "before_feedback": feedback["before_zero_shot"],
                 "after_feedback": feedback["after_contextual_feedback"]}
    out = {}
    for name, m in summaries.items():
        classes = m["per_class"]
        total = sum(c["support"] for c in classes.values())
        # Rounded recalls and supports identify integer true positives on these tiny samples.
        tp = {label: round(c["support"] * c["recall_pct"] / 100) for label, c in classes.items()}
        assert pct(sum(tp.values()), total) == m["end_to_end_accuracy_pct"]
        assert abs(sum(c["f1_pct"] for c in classes.values()) / len(classes) - m["macro_f1_pct"]) <= .011
        assert m["missing_info_recall_pct"] == classes["NOT_ENOUGH_INFO"]["recall_pct"]
        cm = m["confusion_matrix"]
        assert sum(sum(r.values()) for r in cm.values()) == total
        if name != "before_feedback":
            for label, c in classes.items():
                assert sum(cm[label].values()) == c["support"]
                assert pct(cm[label][label], c["support"]) == c["recall_pct"]
                denom = sum(row[label] for row in cm.values())
                assert (pct(cm[label][label], denom) if denom else 0) == c["precision_pct"]
        out[name] = dict(cases=m["sample_count"], requirements=total, true_positives_from_rounded_recalls=tp,
                         verification="summary arithmetic only; original provider responses unavailable")
    out["caveat"] = "Before-feedback confusion matrix maps failed/unmatched requirements to NOT_ENOUGH_INFO; its diagonal is not the accuracy numerator."
    return out


def main():
    result = dict(specialist=verify_specialist(), adaptive=verify_adaptive_saved_summaries(),
                  execution="Offline CPU verification of existing saved outputs; no inference, training or API calls.")
    target = ROOT / "verification_report.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS: specialist raw predictions, every metric, per-class CSVs, confusion matrices and requirement scores agree.")
    print("PASS: adaptive saved summary arithmetic; raw-response replication remains unavailable.")
    print("Report:", target)


if __name__ == "__main__":
    main()
