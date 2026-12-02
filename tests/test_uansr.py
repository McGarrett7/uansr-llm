"""Unit tests (stdlib unittest; also runnable with pytest)."""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from uansr.algorithm import UANSR, UANSRConfig  # noqa: E402
from uansr.baselines import majority_answer  # noqa: E402
from uansr.data import build_all, load_dataset, save_datasets  # noqa: E402
from uansr.experiment import merge_config, run_experiment  # noqa: E402
from uansr.extraction import PropositionExtractor, parse_integer  # noqa: E402
from uansr.generation import make_simulator  # noqa: E402
from uansr.metrics import expected_calibration_error  # noqa: E402
from uansr.schema import KnowledgeItem, Prediction, Query, Sample  # noqa: E402
from uansr.semantic import default_similarity  # noqa: E402
from uansr.stats import summarize  # noqa: E402
from uansr.symbolic import Rule, infer, propagate, resolve_conflicts  # noqa: E402
from uansr.uncertainty import sample_entropy, uncertainty_score  # noqa: E402

PARIS = Query(qid="t-0", task="factual", question="In which city is the Eiffel Tower located?",
              gold="Paris", distractors=["Berlin"], aliases={"Paris": []},
              relation="located_in", subject="Eiffel Tower")
ARITH = Query(qid="t-1", task="arithmetic", question="3+2=?", gold="5", distractors=["6"],
              relation="equals", subject="3+2")


def S(text, ents=(0.1,)):
    return Sample(text=text, token_entropies=list(ents))


class TestUncertainty(unittest.TestCase):
    def test_sample_entropy_bounds(self):
        self.assertAlmostEqual(sample_entropy([5], 5), 0.0)
        self.assertAlmostEqual(sample_entropy([1, 1, 1, 1, 1], 5), 1.0)
        self.assertAlmostEqual(sample_entropy([4, 1], 5),
                               -(0.8 * math.log(0.8) + 0.2 * math.log(0.2)) / math.log(5))

    def test_uncertainty_formula(self):
        self.assertAlmostEqual(uncertainty_score(0.4, 0.2, 0.5, 0.5), 0.3)
        self.assertEqual(uncertainty_score(2.0, 2.0), 1.0)  # clipped
        with self.assertRaises(ValueError):
            uncertainty_score(0.1, 0.1, -1, 0.5)


class TestExtraction(unittest.TestCase):
    def test_surface_forms(self):
        ex = PropositionExtractor()
        for t in ["Paris", "paris.", "It is in Paris.", "The answer is Paris", "Paris, France"]:
            self.assertEqual(ex.extract(t, PARIS), "Paris", t)
        self.assertEqual(ex.extract("Berlin.", PARIS), "Berlin")
        self.assertEqual(ex.render(PARIS, "Paris"), "located_in(Eiffel Tower, Paris)")

    def test_alias_with_comma(self):
        q = Query(qid="t-2", task="factual", question="What is the capital city of United States?",
                  gold="Washington, D.C.", distractors=["New York City"],
                  aliases={"Washington, D.C.": ["Washington DC"], "New York City": ["NYC"]})
        ex = PropositionExtractor()
        self.assertEqual(ex.extract("Washington, D.C.", q), "Washington, D.C.")
        self.assertEqual(ex.extract("washington dc", q), "Washington, D.C.")
        self.assertEqual(ex.extract("NYC", q), "New York City")

    def test_numbers(self):
        ex = PropositionExtractor()
        self.assertEqual(parse_integer("The answer is 12."), 12)
        self.assertEqual(parse_integer("five"), 5)
        self.assertEqual(ex.extract("3+2=? five", ARITH), "5")
        self.assertIsNone(ex.extract("no idea", ARITH))


class TestAlgorithm(unittest.TestCase):
    def test_paper_factual_case(self):
        algo = UANSR(UANSRConfig(k=5, alpha=0.5, beta=0.5, lam=0.5))
        res = algo.run(PARIS, [S("Paris"), S("Berlin"), S("Paris"), S("Paris"), S("Paris")])
        self.assertEqual(res.answer, "Paris")
        c = {x.answer: x for x in res.candidates}
        h = sample_entropy([4, 1], 5)
        self.assertAlmostEqual(c["Paris"].frequency, 0.8)
        self.assertAlmostEqual(c["Paris"].disagreement, 0.2)
        self.assertAlmostEqual(c["Paris"].uncertainty, 0.5 * h + 0.5 * 0.2)
        self.assertAlmostEqual(c["Paris"].confidence, 1 - c["Paris"].uncertainty)
        self.assertAlmostEqual(c["Paris"].score,
                               c["Paris"].frequency * c["Paris"].confidence + 0.5 * c["Paris"].semantic)
        self.assertEqual(len(res.knowledge_base), 1)
        self.assertEqual(res.knowledge_base[0].proposition, "located_in(Eiffel Tower, Paris)")

    def test_arithmetic_conflict(self):
        algo = UANSR(UANSRConfig())
        res = algo.run(ARITH, [S("5"), S("6"), S("5"), S("6"), S("5")])
        self.assertEqual(res.answer, "5")
        self.assertGreater(res.selected.uncertainty, 0.3)

    def test_token_entropy_source(self):
        algo = UANSR(UANSRConfig(entropy_source="token", alpha=1.0, beta=0.0))
        res = algo.run(PARIS, [S("Paris", [0.2]), S("Paris", [0.4]), S("Berlin", [0.9]),
                               S("Paris", [0.3]), S("Paris", [0.1])])
        self.assertAlmostEqual(res.selected.uncertainty, 0.25)

    def test_threshold_abstains(self):
        algo = UANSR(UANSRConfig(tau=0.1))
        res = algo.run(ARITH, [S("5"), S("6"), S("5"), S("6"), S("5")])
        self.assertIsNone(res.selected)
        self.assertEqual(res.knowledge_base, [])

    def test_unparseable_counts_in_k(self):
        algo = UANSR(UANSRConfig())
        res = algo.run(ARITH, [S("5"), S("??"), S("5"), S("5"), S("5")])
        self.assertAlmostEqual(res.candidates[0].frequency, 0.8)

    def test_majority_tie_first_occurrence(self):
        self.assertEqual(majority_answer(["6", "5", "5", "6", None]), ("6", 0.4))


class TestSymbolic(unittest.TestCase):
    def test_conflict_resolution_min_uncertainty(self):
        kb = [KnowledgeItem("p", 1, 0.3, 0.7), KnowledgeItem("p", 0, 0.1, 0.9),
              KnowledgeItem("q", 1, 0.2, 0.8)]
        out = resolve_conflicts(kb, lambda a, b: a.proposition == b.proposition and a.truth != b.truth)
        self.assertEqual({(i.proposition, i.truth) for i in out}, {("p", 0), ("q", 1)})

    def test_maximal_subset_not_empty(self):
        kb = [KnowledgeItem("a", 1, 0.5, 0.5, answer="a"), KnowledgeItem("b", 1, 0.4, 0.6, answer="b")]
        out = infer(kb, conflict=lambda x, y: x.answer != y.answer)
        self.assertEqual([i.answer for i in out], ["b"])

    def test_filtering(self):
        kb = [KnowledgeItem("a", 1, 0.9, 0.1), KnowledgeItem("b", 1, 0.1, 0.9)]
        self.assertEqual([i.proposition for i in infer(kb, tau=0.5)], ["b"])

    def test_propagation_monotone(self):
        kb = [KnowledgeItem("a", 1, 0.1, 0.9), KnowledgeItem("b", 1, 0.3, 0.7)]
        rules = [Rule(("a", "b"), "c"), Rule(("c",), "d")]
        for psi, expect in (("max", 0.3), ("tconorm", 1 - 0.9 * 0.7)):
            out = {i.proposition: i for i in propagate(kb, rules, psi)}
            self.assertAlmostEqual(out["c"].uncertainty, expect)
            self.assertGreaterEqual(out["d"].uncertainty, out["c"].uncertainty - 1e-12)
            self.assertTrue(out["c"].derived)


class TestMetrics(unittest.TestCase):
    def test_paper_table4_from_table2(self):
        w = [0.95, 0.95, 0.872]
        self.assertAlmostEqual(sum(w) / 3, 0.924, places=6)
        self.assertAlmostEqual(expected_calibration_error(w, [True] * 3, 10), 0.076, places=6)

    def test_ece_known(self):
        self.assertAlmostEqual(expected_calibration_error([0.9, 0.9, 0.9, 0.9], [1, 1, 1, 0], 10), 0.15)
        self.assertAlmostEqual(expected_calibration_error([1.0, 0.0], [1, 0], 10), 0.0)

    def test_summary(self):
        s = summarize([1.0, 1.0, 1.0])
        self.assertEqual((s["mean"], s["std"], s["ci_low"]), (1.0, 0.0, 1.0))

    def test_similarity(self):
        self.assertEqual(default_similarity("5", "5"), 1.0)
        self.assertAlmostEqual(default_similarity("5", "6"), 1 - 1 / 6)
        self.assertLess(default_similarity("refrigerator", "cabinet"), 0.3)


class TestData(unittest.TestCase):
    def test_datasets(self):
        data = build_all()
        self.assertEqual({k: len(v) for k, v in data.items()},
                         {"factual": 100, "commonsense": 100, "arithmetic": 100})
        self.assertEqual((data["factual"][0].gold, data["factual"][0].distractors[0]), ("Paris", "Berlin"))
        self.assertEqual((data["commonsense"][0].gold, data["commonsense"][0].distractors[0]),
                         ("refrigerator", "cabinet"))
        self.assertEqual((data["arithmetic"][0].question, data["arithmetic"][0].gold,
                          data["arithmetic"][0].distractors[0]), ("3+2=?", "5", "6"))
        for q in data["arithmetic"]:
            self.assertEqual(str(eval(q.question[:-2])), q.gold)  # noqa: S307 (trusted, generated)
        with tempfile.TemporaryDirectory() as d:
            paths = save_datasets(data, d)
            self.assertEqual(load_dataset(paths["factual"])[5].to_dict(), data["factual"][5].to_dict())


class TestSimulator(unittest.TestCase):
    def test_pattern_counts_and_determinism(self):
        q = build_all()["arithmetic"][0]
        sim = make_simulator(42, "pattern", profiles={"arithmetic": {"pattern": [3, 2]}})
        ex = PropositionExtractor()
        a1 = [ex.extract(s.text, q) for s in sim.sample(q, 5)]
        self.assertEqual(sorted(a1), ["5", "5", "5", "6", "6"])
        sim2 = make_simulator(42, "pattern", profiles={"arithmetic": {"pattern": [3, 2]}})
        self.assertEqual([s.text for s in sim2.sample(q, 5)], [s.text for s in sim.sample(q, 5)])

    def test_stochastic_reproducible(self):
        q = build_all()["factual"][3]
        t1 = [s.text for s in make_simulator(7, "stochastic").sample(q, 5)]
        t2 = [s.text for s in make_simulator(7, "stochastic").sample(q, 5)]
        self.assertEqual(t1, t2)
        for s in make_simulator(7, "stochastic").sample(q, 5):
            self.assertTrue(all(0.0 <= e <= 1.0 for e in s.token_entropies))


class TestEndToEnd(unittest.TestCase):
    def test_paper_setting_runs(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = merge_config({"name": "e2e", "data_dir": "data", "output_dir": "out",
                                "backend": {"type": "simulator", "scenario": "pattern", "profiles": {
                                    "factual": {"pattern": [4, 1]}, "commonsense": {"pattern": [4, 1]},
                                    "arithmetic": {"pattern": [3, 2]}}}})
            out = run_experiment(cfg, root=d)
            m = out["seed_results"][0]["metrics"]
            for name in ("Standard LLM", "Self-consistency", "UANSR"):
                self.assertEqual(m[name]["overall"]["accuracy"], 1.0)
            self.assertEqual(m["UANSR"]["overall"]["consistency"], 1.0)
            self.assertTrue(os.path.exists(os.path.join(out["out_dir"], "tables.tex")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
