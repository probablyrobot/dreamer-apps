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


if __name__ == "__main__":
    unittest.main()
