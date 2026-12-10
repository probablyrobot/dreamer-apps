"""The apps' trees, from readings given to them."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import apps  # noqa: E402


def find(node, key):
    if node.get("key") == key:
        return node
    for child in node.get("children") or []:
        got = find(child, key)
        if got:
            return got
    return None


class GpuTree(unittest.TestCase):
    def test_readings_become_gauges_a_chart_and_the_processes(self):
        tree = apps.gpu_tree(apps.SAMPLE_GPU, apps.SAMPLE_HISTORY, "updated", False)
        root = tree["root"]
        self.assertEqual(find(root, "util-0")["label"], "97% utilisation")
        self.assertAlmostEqual(find(root, "mem-0")["ratio"], 20110 / 24564)
        self.assertEqual(find(root, "facts-0")["text"], "71 °C   348 W of 450 W   fan 62%")
        chart = find(root, "chart-0")
        self.assertEqual([s["name"] for s in chart["series"]], ["utilisation %", "memory %"])
        self.assertEqual(chart["x"], "time")
        rows = find(root, "processes")["children"]
        # The largest first, and a training run marked.
        self.assertEqual([r["key"] for r in rows], ["4242", "977"])
        self.assertIn("[run] python3.12 train.py", rows[0]["cells"][0])
        self.assertIn("19.3 GB", rows[0]["cells"][0])

    def test_what_is_not_reported_is_said_not_drawn_as_zero(self):
        data = {"at": 1.0, "error": None, "processes": [],
                "gpus": [{"index": 0, "name": "Tesla T4", "util": None, "mem_used": None, "mem_total": 15360.0,
                          "temp": 40.0, "power": None, "power_limit": 70.0, "fan": None}]}
        root = apps.gpu_tree(data, {}, "updated", False)["root"]
        self.assertEqual(find(root, "util-0")["type"], "text")
        self.assertEqual(find(root, "mem-0")["type"], "text")
        self.assertEqual(find(root, "facts-0")["text"], "40 °C")
        self.assertIsNone(find(root, "chart-0"))
        self.assertIsNotNone(find(root, "idle"))

    def test_no_gpu_tool_shows_why_and_the_page_is_one_web_node(self):
        root = apps.gpu_tree({"error": "nvidia-smi is not installed on this machine", "gpus": [], "processes": []}, {}, "updated", False)["root"]
        self.assertEqual(find(root, "error")["text"], "nvidia-smi is not installed on this machine")
        self.assertIsNone(find(root, "idle"))
        page = apps.gpu_tree(apps.SAMPLE_GPU, {}, "updated", True)["root"]
        self.assertEqual((page["type"], page["src"]), ("web", "http://127.0.0.1:47620/gpu.html"))
        self.assertEqual(find(apps.gpu_tree({}, {}, "starting", False)["root"], "waiting")["type"], "text")

    def test_words(self):
        self.assertEqual([apps.age(s) for s in (5, 600, 7200, 200000)], ["5s", "10m", "2h 00m", "2d 7h"])
        self.assertEqual(apps.short_command("/a/b/python3 train.py"), "python3 train.py")
        self.assertEqual(len(apps.short_command("/a/python3 " + "x" * 200)), 60)


class RunTrees(unittest.TestCase):
    def test_the_list_marks_the_chosen_run_and_holds_the_cursor(self):
        tree = apps.runs_tree(apps.SAMPLE_RUNS, "p-900-1", "updated", False)
        root = tree["root"]
        self.assertEqual((root["type"], root["selected"], tree["focus"]), ("list", "p-900-1", "runs"))
        lines = [c["cells"][0] for c in root["children"]]
        self.assertTrue(lines[0].startswith("> running   25%  loss 1.103"), lines[0])
        self.assertIn("6m left", lines[0])
        self.assertTrue(lines[0].endswith("lora-r16   tuning with QLoRA (4-bit, r=16), supervised"), lines[0])
        # A run that earns rewards is read by its reward.
        self.assertTrue(lines[1].startswith("  ended    100%  reward 187.4"), lines[1])
        self.assertTrue(lines[2].rstrip().endswith("full-finetune"), lines[2])
        # A cursor on a run that is gone falls back to the first.
        self.assertEqual(apps.runs_tree(apps.SAMPLE_RUNS, "gone", "", False)["root"]["selected"], "w-sample")
        self.assertEqual(apps.runs_tree({"runs": []}, None, "", False)["root"]["type"], "text")
        self.assertEqual(apps.step_cursor(apps.SAMPLE_RUNS["runs"], "w-sample", 1), "p-900-1")
        self.assertEqual(apps.step_cursor(apps.SAMPLE_RUNS["runs"], "w-old", 1), "w-old")
        self.assertIsNone(apps.step_cursor([], None, 1))

    def test_one_run_shows_progress_charts_and_where_numbers_came_from(self):
        root = apps.run_tree(apps.SAMPLE_RUN, apps.SAMPLE_LOG, "updated", False)["root"]
        self.assertEqual(find(root, "head")["text"], "running   tuning with QLoRA (4-bit, r=16), supervised   meta-llama/Llama-3.2-3B   transformers   GPU 0, 19.3 GB")
        self.assertEqual(find(root, "size")["text"], "trains 9.2M of 3.2B parameters (0.28%)   base loaded in 4-bit   51.8k examples")
        progress = find(root, "progress")
        self.assertEqual((progress["type"], progress["ratio"]), ("progress", 0.25))
        self.assertEqual(progress["label"], "step 250 of 1000   25%   2.08 steps/s   6m left")
        self.assertEqual([s["name"] for s in find(root, "chart-loss")["series"]], ["eval_loss", "loss"])
        self.assertIsNotNone(find(root, "chart-lr"))
        self.assertIsNone(find(root, "chart-other"))
        self.assertEqual(find(root, "foot")["text"], "read from wrapper   checkpoints at 100, 200")
        # The newest line of its output; the rest is on the page.
        self.assertEqual(find(root, "output")["text"], "25%|##5       | 250/1000 [02:00<06:00,  2.08it/s]")

    def test_a_run_that_reports_little_says_so(self):
        run = {"id": "p-1-1", "name": "train.py", "state": "ended", "step": None, "total": None, "last": {}, "error": "killed"}
        root = apps.run_tree(run, None, "updated", False)["root"]
        self.assertEqual(find(root, "progress"), {"key": "progress", "type": "text", "text": "no progress reported yet"})
        self.assertEqual(find(root, "error")["text"], "ended with: killed")
        self.assertIsNone(find(root, "output"))
        self.assertEqual(apps.run_tree(None, None, "", False)["root"]["type"], "text")
        self.assertEqual(apps.progress_words({"step": 40, "rate": 0.25}), "step 40   4.0 s/step")

    def test_a_run_that_earns_rewards_shows_them_before_its_loss(self):
        run = dict(apps.SAMPLE_RUN, charts={"loss": apps.SAMPLE_RUN["charts"]["loss"],
                                            "reward": [{"name": "rollout/ep_rew_mean", "points": [[100, 20.0], [200, 90.0]]}]})
        tabs = find(apps.run_tree(run, None, "", False)["root"], "charts")
        self.assertEqual((tabs["type"], tabs["active"], [c["key"] for c in tabs["children"]]), ("tabs", 0, ["chart-reward", "chart-loss"]))
        # Right turns to the next chart, and round again.
        self.assertEqual([find(apps.run_tree(run, None, "", False, tab)["root"], "charts")["active"] for tab in (1, 2, -1)], [1, 0, 1])
        self.assertEqual([apps.count(n) for n in (950, 52000, 16800000, 3221924864)], ["950", "52k", "16.8M", "3.2B"])
        self.assertEqual(apps.trained_words({"trainable": 3000, "total": 6000}), "trains 3k of 6k parameters (50%)")
        self.assertEqual(apps.trained_words({}), "")

    def test_numbers(self):
        self.assertEqual([apps.number(v) for v in (None, 0, 1.10341, 0.00015, 123456.0, 2e-5)],
                         ["–", "0", "1.103", "1.50e-04", "1.23e+05", "2.00e-05"])
        self.assertEqual(apps.main_loss({"eval_loss": 2.0, "loss": 1.0}), 1.0)
        self.assertEqual(apps.main_loss({"val_loss": 2.0}), 2.0)
        self.assertIsNone(apps.main_loss({"accuracy": 1}))


if __name__ == "__main__":
    unittest.main()
