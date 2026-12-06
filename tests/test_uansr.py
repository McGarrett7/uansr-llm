"""Unit test (unittest của stdlib; cũng chạy được bằng pytest)."""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from uansr.algorithm import UANSR, UANSRConfig  # noqa: E402
from uansr.baselines import majority_answer  # noqa: E402
from uansr.data import build_all, load_dataset, save_datasets  # noqa: E402
from uansr.experiment import merge_config, overall_summary, run_experiment  # noqa: E402
from uansr.extraction import PropositionExtractor, parse_integer  # noqa: E402
from uansr.generation import make_simulator  # noqa: E402
from uansr.generation.api_backend import APIBackend, entropies_from_logprobs  # noqa: E402
from uansr.generation.hf_backend import answer_span, query_seed  # noqa: E402
from uansr.metrics import compute_all, expected_calibration_error  # noqa: E402
from uansr.schema import KnowledgeItem, Prediction, Query, Sample  # noqa: E402
from uansr.semantic import default_similarity, similarity_with_numeric_closeness  # noqa: E402
from uansr.stats import summarize  # noqa: E402
from uansr.symbolic import Rule, infer, propagate, resolve_conflicts  # noqa: E402
from uansr.uncertainty import sample_entropy, token_entropy, uncertainty_score  # noqa: E402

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
        self.assertEqual(uncertainty_score(2.0, 2.0), 1.0)  # bị cắt (clip)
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

    def test_compound_number_words(self):
        self.assertEqual(parse_integer("The answer is thirty-five"), 35)
        self.assertEqual(parse_integer("twenty one"), 21)
        self.assertEqual(parse_integer("one hundred and twenty"), 120)
        self.assertEqual(parse_integer("It is one hundred forty-four."), 144)
        self.assertEqual(parse_integer("two thousand and five"), 2005)

    def test_hyphen_is_operator_not_sign(self):
        self.assertEqual(parse_integer("47-12=35"), 35)
        self.assertEqual(parse_integer("12-47"), 47)
        self.assertEqual(parse_integer("The result is -3"), -3)

    def test_free_form_sentences(self):
        ex = PropositionExtractor()
        for t in ["The city of Paris", "Paris is the answer", "I think it's Paris.",
                  "The answer is Paris, not Berlin."]:
            self.assertEqual(ex.extract(t, PARIS), "Paris", t)
        self.assertEqual(ex.extract("Probably Berlin", PARIS), "Berlin")
        q = Query(qid="t-3", task="factual", question="?", gold="New York City",
                  distractors=["Boston"], aliases={"New York City": ["New York", "NYC"]})
        self.assertEqual(ex.extract("It is located in New York City, USA", q), "New York City")
        self.assertEqual(ex.extract("Somewhere unknown", q), "somewhere unknown")  # câu trả lời mở được giữ nguyên

    def test_plural_surface_forms(self):
        ex = PropositionExtractor()
        q = Query(qid="t-5", task="commonsense", question="Where do cows sleep on a farm?",
                  gold="barn", distractors=["kennel", "garage"])
        for t in ["In barns", "barns", "Barn.", "They sleep in barns at night"]:
            self.assertEqual(ex.extract(t, q), "barn", t)
        self.assertEqual(ex.extract("garages", q), "garage")
        self.assertEqual(ex.extract("Runway", q), "runway")  # câu trả lời không liên quan không được ánh xạ


class TestAlgorithm(unittest.TestCase):
    def test_factual_4_1_case(self):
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

    def test_token_entropy_not_length_biased(self):
        # cùng entropy của decision-token; câu trả lời 3 token không được trông chắc chắn hơn
        short = token_entropy([[0.6]])
        long_ = token_entropy([[0.6, 0.01, 0.01]])
        self.assertAlmostEqual(short, long_)
        self.assertLess(token_entropy([[0.6, 0.01, 0.01]], agg="mean"), short)  # độ lệch (bias) cũ
        with self.assertRaises(ValueError):
            UANSRConfig(token_entropy_agg="median")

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
    def test_mean_w_and_ece_when_all_correct(self):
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
        self.assertEqual(default_similarity("5", "6"), 0.0)  # không tính điểm một phần cho số
        self.assertAlmostEqual(similarity_with_numeric_closeness("5", "6"), 1 - 1 / 6)
        self.assertLess(default_similarity("refrigerator", "cabinet"), 0.3)

    def test_semantic_does_not_leak_gold_on_ties(self):
        # 5 câu trả lời khác nhau, gold (35) nằm giữa các distractor đối xứng:
        # khi không có đa số, s_j không được làm nổi bật riêng câu trả lời gold
        q = Query(qid="t-4", task="arithmetic", question="47-12=?", gold="35",
                  distractors=["36", "34", "45", "25"], relation="equals", subject="47-12")
        res = UANSR(UANSRConfig()).run(q, [S("36"), S("34"), S("35"), S("45"), S("25")])
        self.assertEqual(len({round(c.score, 12) for c in res.candidates}), 1)
        self.assertEqual(res.answer, "36")  # hòa -> lấy lần xuất hiện đầu tiên, giống self-consistency

    def test_overall_summary_handles_missing_ece(self):
        cfg = merge_config({"tasks": ["factual", "arithmetic"]})
        preds = [Prediction("a", "factual", "UANSR", "Paris", True, 0.8),
                 Prediction("b", "arithmetic", "UANSR", None, False, None)]
        metrics = {"UANSR": {t: compute_all([p for p in preds if p.task == t]) for t in cfg["tasks"]}}
        metrics["UANSR"]["overall"] = compute_all(preds)
        s = overall_summary(cfg, {"metrics": metrics, "predictions": {"UANSR": preds}})
        self.assertAlmostEqual(s["unit_task"]["ece_mean_over_tasks"], 0.2)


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
        questions = {q.subject: q.question for q in data["factual"]}
        self.assertEqual(questions["Big Ben"], "In which city is Big Ben located?")
        self.assertEqual(questions["Eiffel Tower"], "In which city is the Eiffel Tower located?")
        self.assertEqual(questions["United States"], "What is the capital city of the United States?")
        self.assertEqual(questions["France"], "What is the capital city of France?")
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

    def test_greedy_modes(self):
        data = build_all()
        qs = data["arithmetic"]
        ex = PropositionExtractor()
        pat = make_simulator(1, "pattern", profiles={"arithmetic": {"pattern": [3, 2]}})
        self.assertEqual(pat.cfg.greedy_mode, "gold")
        stoch = make_simulator(1, "stochastic")
        self.assertEqual(stoch.cfg.greedy_mode, "sample")
        oracle = make_simulator(1, "stochastic", greedy_mode="oracle")
        sampled, argmax = [], []
        for q in qs:
            stoch.sample(q, 5)
            oracle.sample(q, 5)
            _, pi = stoch.answer_distribution(q, 5)
            argmax.append(int(pi.argmax()) == 0)
            self.assertEqual(oracle.greedy(q).text, ([q.gold] + q.distractors)[int(pi.argmax())])
            sampled.append(ex.is_correct(q, ex.extract(stoch.greedy(q).text, q)))
        # output đơn lẻ không phải oracle mắc lỗi mà oracle không mắc
        self.assertLess(sum(sampled), sum(argmax))
        self.assertEqual(stoch.greedy(qs[3]).text, stoch.greedy(qs[3]).text)  # tất định
        with self.assertRaises(ValueError):
            make_simulator(1, "stochastic", greedy_mode="nope")


class TestAPIBackend(unittest.TestCase):
    """Backend tương thích OpenAI với lời gọi HTTP được mock (không dùng mạng, không lộ key)."""

    def _backend(self, cache_dir):
        os.environ["UANSR_TEST_KEY"] = "dummy"
        return APIBackend(base_url="https://example.invalid/v1", model="m", seed=42,
                          api_key_env="UANSR_TEST_KEY", cache_dir=cache_dir, logprobs=False)

    def test_requests_seeds_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            b = self._backend(d)
            calls = []

            def fake_post(body):
                calls.append(body)
                return {"choices": [{"message": {"content": "The answer is Paris.\nextra"}}]}
            b._post = fake_post
            ss = b.sample(PARIS, 5)
            self.assertEqual([s.text for s in ss], ["The answer is Paris."] * 5)
            self.assertEqual(len({c["seed"] for c in calls}), 5)
            self.assertTrue(all(c["temperature"] == 0.7 and "logprobs" not in c for c in calls))
            g = b.greedy(PARIS)
            self.assertEqual(calls[-1]["temperature"], 0.0)
            self.assertNotIn("top_p", calls[-1])
            n = len(calls)
            b.sample(PARIS, 5)
            b.greedy(PARIS)
            self.assertEqual(len(calls), n)  # lấy từ cache
            self.assertEqual(g.token_entropies, [])

    def test_prefetch_fills_cache_with_same_requests(self):
        with tempfile.TemporaryDirectory() as d:
            b = self._backend(d)
            calls = []

            def fake_post(body):
                calls.append(body)
                return {"choices": [{"message": {"content": f"ans {body['seed']}"}}]}
            b._post = fake_post
            qs = [PARIS, ARITH]
            b.prefetch(qs, 5, workers=8)
            self.assertEqual(len(calls), 12)
            seq = [[s.text for s in b.sample(q, 5)] + [b.greedy(q).text] for q in qs]
            self.assertEqual(len(calls), 12)  # vòng lặp được lấy hoàn toàn từ cache
            b2 = self._backend(None)
            b2._post = fake_post
            self.assertEqual(seq, [[s.text for s in b2.sample(q, 5)] + [b2.greedy(q).text] for q in qs])

    def test_special_tokens_stripped(self):
        b = self._backend(None)
        b._post = lambda body: {"choices": [{"message": {"content": "Paris<｜begin▁of▁sentence｜>"}}]}
        self.assertEqual(b.greedy(PARIS).text, "Paris")

    def test_rate_limit_waits_then_succeeds(self):
        import io
        import urllib.error
        from unittest import mock
        b = self._backend(None)
        b.max_rate_wait = 0.05
        responses = [urllib.error.HTTPError("u", 429, "limit", {}, io.BytesIO(b'{"error":"limit"}')),
                     urllib.error.HTTPError("u", 429, "limit", {}, io.BytesIO(b'{"error":"limit"}'))]

        class Ok:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"choices": [{"message": {"content": "Paris"}}]}'

        def fake_urlopen(req, timeout):
            if responses:
                raise responses.pop(0)
            return Ok()
        with mock.patch("urllib.request.urlopen", fake_urlopen), \
                mock.patch.object(b, "_on_rate_limit", wraps=b._on_rate_limit) as spy, \
                mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(b.greedy(PARIS).text, "Paris")
        self.assertEqual(spy.call_count, 2)
        self.assertEqual(b._rate_wait, 0.0)  # đặt lại sau khi thành công

    def test_truncated_cache_file_is_refetched(self):
        with tempfile.TemporaryDirectory() as d:
            b = self._backend(d)
            b._post = lambda body: {"choices": [{"message": {"content": "Paris"}}]}
            b.greedy(PARIS)
            for root, _, files in os.walk(d):
                for f in files:
                    with open(os.path.join(root, f), "w") as fh:
                        fh.write('{"choi')  # mô phỏng tiến trình bị kill giữa lúc ghi
            self.assertEqual(b.greedy(PARIS).text, "Paris")

    def test_missing_key(self):
        os.environ.pop("UANSR_MISSING_KEY", None)
        with self.assertRaises(RuntimeError):
            APIBackend(base_url="https://x/v1", model="m", api_key_env="UANSR_MISSING_KEY", cache_dir=None)

    def test_entropies_from_logprobs(self):
        content = [{"token": "Paris", "logprob": -0.1,
                    "top_logprobs": [{"logprob": math.log(0.5)}, {"logprob": math.log(0.5)}]},
                   {"token": ".", "logprob": -0.01, "top_logprobs": [{"logprob": 0.0}]}]
        texts, ents, total = entropies_from_logprobs(content, 20)
        self.assertEqual(texts, ["Paris", "."])
        self.assertAlmostEqual(ents[0], 1.0)
        self.assertEqual(ents[1], 0.0)
        self.assertAlmostEqual(total, -0.11)


class TestHFHelpers(unittest.TestCase):
    """Các hàm helper thuần của HF backend (không cần torch / model)."""

    def test_answer_span(self):
        self.assertEqual(answer_span(["The", " answer", " is", " Paris", "."]), (3, 4))
        self.assertEqual(answer_span(["Par", "is"]), (0, 2))
        self.assertEqual(answer_span(["It", " is", " in", " New", " York", " City", "."]), (3, 6))
        self.assertEqual(answer_span(["The", " ans", "wer", " is", " 3", "5"]), (4, 6))
        self.assertEqual(answer_span(["."]), (0, 1))  # không nhận diện được gì: lấy toàn bộ khoảng
        self.assertEqual(answer_span([]), (0, 0))

    def test_query_seed(self):
        self.assertEqual(query_seed(42, "fact-001"), query_seed(42, "fact-001"))
        self.assertNotEqual(query_seed(42, "fact-001"), query_seed(42, "fact-002"))
        self.assertNotEqual(query_seed(42, "fact-001"), query_seed(43, "fact-001"))


class TestEndToEnd(unittest.TestCase):
    def test_controlled_simulation_runs(self):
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
