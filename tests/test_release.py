"""Offline release checks: recorded metrics, model-free scoring, immutable splits."""
import hashlib, json, unittest
from pathlib import Path
from baseline_eval import predicted, score
from fetch_dataset import FILES
ROOT = Path(__file__).resolve().parents[1]
def load(name):
    return json.loads((ROOT / name).read_text())
class ReleaseTests(unittest.TestCase):
    def test_frozen_splits(self):
        a, b = (load(f"data/manifests/{v}.json") for v in ("v1","v2"))
        self.assertEqual((a["splits"]["train"]["rows"],b["splits"]["train"]["rows"]), (6977,7000))
        for split, n in (("dev",851),("heldout",862)):
            self.assertEqual(a["splits"][split]["rows"], n)
            self.assertEqual(a["files_sha256"][split+".jsonl"], b["files_sha256"][split+".jsonl"])
        self.assertEqual(a["raw_pref_sha256"], FILES["train_pref.parquet"][1])
        self.assertEqual(a["raw_official_mcq_sha256"], FILES["test_mcq.parquet"][1])
    def test_paired_metrics(self):
        data=[load(f"experiments/heldout/{v}/metrics.json") for v in ("original_heldout_paired","v1_heldout_paired","repaired-v2")]
        self.assertTrue(all(d["rows"]==862 for d in data))
        self.assertEqual(len({d["run"]["data_sha256"] for d in data}),1)
        self.assertEqual([round(d["end_to_end_exact_call_or_correct_heuristic_noncall_route"]*862) for d in data],[480,672,672])
        self.assertEqual([round(d["full_call_accuracy_over_expected_call_rows"]*272) for d in data],[178,181,185])
    def test_predeclared_guardrail(self):
        s=load("experiments/selection/selection.json")
        b=s["dev_candidates"][0]["noncall_false_call_rate"]
        elig=[d for d in s["dev_candidates"] if d["noncall_false_call_rate"]<=b+.03]
        winner=max(elig,key=lambda d:(d["end_to_end_exact_call_or_correct_heuristic_noncall_route"],d["full_call_accuracy_over_expected_call_rows"],d["tool_name_accuracy_over_expected_call_rows"],-d["noncall_false_call_rate"]))
        self.assertEqual(winner["name"],s["name"])
    def test_no_tool_execution(self):
        self.assertEqual(predicted("Which day should I count emails for?")[0],"clarify")
        self.assertEqual(predicted("I cannot access that service.")[0],"cannot")
if __name__=="__main__":
    unittest.main()
