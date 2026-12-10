"""train-probe against recorded output and files it builds itself.

    python3 -m unittest discover -s train-probe/tests
"""

import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import probe  # noqa: E402

GPUS = """0, GPU-aaaa, NVIDIA GeForce RTX 3090 Ti, 97, 20110, 24564, 71, 348.20, 450.00, 62
1, GPU-bbbb, Tesla T4, [N/A], 3, 15360, 40, [N/A], 70.00, [N/A]
"""
APPS = """GPU-aaaa, 4242, 19800, /home/u/venv/bin/python3.12
GPU-aaaa, 7, 228, /opt/chrome/chrome --a=1,2 --b
"""


def pb_varint(n):
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def pb(number, wire, payload):
    key = pb_varint(number << 3 | wire)
    if wire == 2:
        return key + pb_varint(len(payload)) + payload
    return key + payload


def tb_record(step, tag, value, as_tensor=False):
    if as_tensor:
        tensor = pb(1, 0, pb_varint(1)) + pb(4, 2, struct.pack("<f", value))
        val = pb(1, 2, tag.encode()) + pb(8, 2, tensor)
    else:
        val = pb(1, 2, tag.encode()) + pb(2, 5, struct.pack("<f", value))
    event = pb(1, 1, struct.pack("<d", 1.0)) + pb(2, 0, pb_varint(step)) + pb(5, 2, pb(1, 2, val))
    return struct.pack("<Q", len(event)) + b"\0\0\0\0" + event + b"\0\0\0\0"


def fake_smi(directory, gpus=GPUS, apps=APPS, fail=None):
    path = os.path.join(directory, "nvidia-smi")
    with open(path, "w") as f:
        if fail:
            f.write("#!/bin/sh\ncat >&2 <<'X'\n%s\nX\nexit 9\n" % fail)
        else:
            f.write("#!/bin/sh\ncase \"$1\" in\n  --query-gpu=*) cat <<'X'\n%sX\n;;\n  *) cat <<'X'\n%sX\n;;\nesac\n" % (gpus, apps))
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    return path


def fake_proc(directory, pid, argv, cwd, out=None, start_ticks=5000):
    """A /proc with one process, as far as the probe reads it."""
    root = os.path.join(directory, "proc")
    base = os.path.join(root, str(pid))
    os.makedirs(os.path.join(base, "fd"), exist_ok=True)
    with open(os.path.join(root, "stat"), "w") as f:
        f.write("cpu 1 2 3\nbtime 1700000000\n")
    with open(os.path.join(base, "cmdline"), "wb") as f:
        f.write(b"\0".join(a.encode() for a in argv) + b"\0")
    with open(os.path.join(base, "stat"), "w") as f:
        f.write("%d (python 3 x) S " % pid + " ".join(["0"] * 18) + " %d 0 0\n" % start_ticks)
    os.symlink(cwd, os.path.join(base, "cwd"))
    if out:
        os.symlink(out, os.path.join(base, "fd", "1"))
    return root


class Parsing(unittest.TestCase):
    def test_gpus_keep_missing_values_missing(self):
        gpus = probe.parse_gpus(GPUS)
        self.assertEqual([g["index"] for g in gpus], [0, 1])
        self.assertEqual(gpus[0]["util"], 97.0)
        self.assertEqual(gpus[0]["mem_total"], 24564.0)
        self.assertEqual(gpus[0]["power"], 348.2)
        # Not reported is not zero.
        self.assertIsNone(gpus[1]["util"])
        self.assertIsNone(gpus[1]["power"])
        self.assertIsNone(gpus[1]["fan"])

    def test_a_process_name_with_commas_stays_whole(self):
        apps = probe.parse_apps(APPS)
        self.assertEqual(apps[0]["pid"], 4242)
        self.assertEqual(apps[1]["name"], "/opt/chrome/chrome --a=1,2 --b")

    def test_trainer_state_gives_progress_and_points(self):
        state = {"global_step": 300, "max_steps": 1000, "epoch": 0.9, "num_train_epochs": 3,
                 "best_metric": 0.41, "log_history": [
                     {"step": 100, "epoch": 0.3, "loss": 1.5, "learning_rate": 2e-4},
                     {"step": 200, "epoch": 0.6, "loss": 1.1, "learning_rate": 1.5e-4},
                     {"step": 200, "epoch": 0.6, "eval_loss": 1.2},
                     {"step": "bad"}, "bad"]}
        got = probe.from_trainer_state(state)
        self.assertEqual((got["step"], got["total"]), (300, 1000))
        self.assertEqual(len(got["points"]), 3)
        self.assertEqual(got["points"][2]["metrics"], {"eval_loss": 1.2})
        self.assertIsNone(probe.from_trainer_state([1]))
        # A run by epochs has no total of steps.
        self.assertIsNone(probe.from_trainer_state({"max_steps": -1})["total"])

    def test_adapter_config_gives_the_lora_shape(self):
        got = probe.from_adapter_config({"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": ["v_proj", "q_proj"], "bias": "none"})
        self.assertEqual(got, {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]})

    def test_tensorboard_scalars_in_both_encodings_and_a_cut_file(self):
        data = tb_record(10, "train/loss", 1.5) + tb_record(20, "train/loss", 1.25, as_tensor=True) + tb_record(20, "lr", 0.5)
        self.assertEqual(probe.tb_events(data), [(10, "train/loss", 1.5), (20, "train/loss", 1.25), (20, "lr", 0.5)])
        # Still being written: the whole records are read, the cut one is not.
        self.assertEqual(len(probe.tb_events(data[:-7])), 2)
        self.assertEqual(probe.tb_events(b"\x05garbage"), [])
        points = probe.points_of(probe.tb_events(data))
        self.assertEqual(points[1], {"step": 20, "epoch": None, "metrics": {"train/loss": 1.25, "lr": 0.5}})

    def test_lightning_metrics_csv(self):
        text = "epoch,step,train_loss,val_loss\n0,49,0.9,\n0,99,0.7,\n0,99,,0.8\n,x,1,\n"
        points = probe.from_metrics_csv(text)
        self.assertEqual([p["step"] for p in points], [49, 99, 99])
        self.assertEqual(points[2]["metrics"], {"val_loss": 0.8})

    def test_printed_output_gives_the_last_bar_and_the_logged_dicts(self):
        text = (" 10%|#   | 100/1000 [00:50<07:30,  2.00it/s]\r 12%|#   | 120/1000 [01:00<07:20,  2.00it/s]\n"
                "{'loss': 1.234, 'grad_norm': 0.5, 'learning_rate': 0.0002, 'epoch': 0.12}\n"
                " 13%|#   | 130/1000 [01:05<14:30,  2.00s/it]\n")
        got = probe.from_output(text)
        self.assertEqual((got["step"], got["total"], got["rate"]), (130, 1000, 0.5))
        self.assertEqual(got["points"][0]["metrics"]["loss"], 1.234)
        self.assertEqual(probe.from_output("nothing here")["step"], None)

    def test_arguments(self):
        argv = ["/v/bin/python3.12", "-u", "train.py", "--output_dir=out", "--model_name_or_path", "meta/llama"]
        self.assertTrue(probe.is_python(argv))
        self.assertFalse(probe.is_python(["/opt/chrome/chrome"]))
        self.assertEqual(probe.script_of(argv), "train.py")
        self.assertEqual(probe.script_of(["python", "-m", "axolotl.cli.train", "c.yml"]), "axolotl.cli.train")
        self.assertEqual(probe.option(argv, ["--output_dir"]), "out")
        self.assertEqual(probe.option(argv, ["--model", "--model_name_or_path"]), "meta/llama")

    def test_metrics_go_to_the_chart_they_belong_on(self):
        kinds = {n: probe.kind_of(n) for n in ("loss", "eval_loss", "train/loss", "learning_rate", "lr-AdamW", "eval_accuracy",
                                               "grad_norm", "eval_runtime", "train_samples_per_second", "epoch", "total_flos")}
        self.assertEqual(kinds, {"loss": "loss", "eval_loss": "loss", "train/loss": "loss", "learning_rate": "lr", "lr-AdamW": "lr",
                                 "eval_accuracy": "other", "grad_norm": "other", "eval_runtime": None,
                                 "train_samples_per_second": None, "epoch": None, "total_flos": None})
        points = [{"step": 10, "metrics": {"loss": 2.0, "learning_rate": 1e-4, "eval_runtime": 3.0}},
                  {"step": 20, "metrics": {"loss": 1.5, "eval_loss": 1.8, "bad": float("nan")}},
                  {"step": None, "metrics": {"loss": 9.0}}]
        charts = probe.charts_of(points)
        self.assertEqual(charts["loss"], [{"name": "eval_loss", "points": [[20, 1.8]]}, {"name": "loss", "points": [[10, 2.0], [20, 1.5]]}])
        self.assertEqual(charts["lr"], [{"name": "learning_rate", "points": [[10, 1e-4]]}])
        self.assertNotIn("other", charts)

    def test_a_run_is_described_by_what_tells_its_kind(self):
        def kind(told=None, peft=None, config=None, command=None, metrics=()):
            run = {"told": told, "peft": peft, "config": config or {}, "command": command,
                   "points": [{"step": 1, "metrics": {m: 1.0 for m in metrics}}] if metrics else []}
            return probe.describe(run)

        lora = {"peft_type": "LORA", "r": 16, "base_model_name_or_path": "meta/llama"}
        # From the hook: exact.
        k = kind({"trainer": "SFTTrainer", "pretrained": True, "full": False, "bits": 4, "trainable": 10, "total": 1000, "examples": 50}, lora)
        self.assertEqual(k["label"], "tuning with QLoRA (4-bit, r=16), supervised")
        self.assertEqual((k["stage"], k["method"], k["base"], k["bits"], k["trainable"], k["examples"]), ("tuning", "QLoRA", "meta/llama", 4, 10, 50))
        self.assertEqual(kind({"trainer": "Trainer", "pretrained": True, "full": False}, lora)["label"], "tuning with LoRA (r=16), supervised")
        self.assertEqual(kind({"trainer": "Trainer", "pretrained": True, "full": True})["label"], "full fine-tuning, supervised")
        self.assertEqual(kind({"trainer": "Trainer", "pretrained": False, "full": True})["label"], "training from scratch, supervised")
        self.assertEqual(kind({"trainer": "Trainer", "pretrained": True, "full": True, "resumed": True})["label"], "full fine-tuning, resumed, supervised")
        self.assertEqual(kind({"trainer": "DPOTrainer", "pretrained": True, "full": False}, dict(lora, use_dora=True))["label"],
                         "tuning with DoRA (r=16), preference tuning (DPO)")
        self.assertEqual(kind({"trainer": "GRPOTrainer", "pretrained": True, "full": False}, lora)["label"],
                         "tuning with LoRA (r=16), reinforcement learning (GRPO)")
        self.assertEqual(kind({"trainer": "PPO", "rl_from_scratch": True})["label"], "training from scratch, reinforcement learning (PPO)")
        self.assertEqual(kind({"trainer": "PPO", "rl_from_scratch": False})["label"], "continuing, reinforcement learning (PPO)")
        self.assertEqual(kind({"trainer": "RewardTrainer", "pretrained": True, "full": True})["label"], "full fine-tuning, reward model")
        # Without the hook: the files, the metric names, the command line.
        self.assertEqual(kind(peft={"peft_type": "IA3"})["label"], "tuning with IA³")
        self.assertEqual(kind(peft=lora, command=["python", "train.py", "--load_in_4bit"])["label"], "tuning with QLoRA (4-bit, r=16)")
        self.assertEqual(kind(metrics=["rewards/chosen", "rewards/rejected", "loss"])["aim"], "preference tuning")
        self.assertEqual(kind(metrics=["rollout/ep_rew_mean", "train/value_loss"])["aim"], "reinforcement learning")
        self.assertEqual(kind(command=["python", "/x/run_dpo.py"])["aim"], "preference tuning (DPO)")
        self.assertEqual(kind(command=["python", "qlora.py"], config={"model": "meta/llama"})["label"], "tuning with QLoRA (4-bit)")
        self.assertEqual(kind(config={"model": "meta/llama"}, command=["python", "train.py"])["label"], "tuning")
        # Nothing tells: nothing is said.
        nothing = kind(command=["python", "train.py"], metrics=["loss"])
        self.assertEqual((nothing["label"], nothing["stage"], nothing["method"], nothing["aim"]), ("", None, None, None))
        # A word inside another is not the word.
        self.assertIsNone(kind(command=["python", "explorer.py", "--support", "x"])["aim"])

    def test_rewards_have_a_chart_of_their_own(self):
        kinds = {n: probe.kind_of(n) for n in ("reward", "rollout/ep_rew_mean", "rewards/chosen", "charts/episodic_return",
                                               "rewards/accuracies", "train/value_loss", "train/approx_kl")}
        self.assertEqual(kinds, {"reward": "reward", "rollout/ep_rew_mean": "reward", "rewards/chosen": "reward",
                                 "charts/episodic_return": "reward", "rewards/accuracies": "other",
                                 "train/value_loss": "loss", "train/approx_kl": "other"})

    def test_thinning_keeps_peaks(self):
        rows = [(float(i), 5.0) for i in range(1000)]
        rows[503] = (503.0, 99.0)
        thinned = probe.thin(rows, 100)
        self.assertLessEqual(len(thinned), 100)
        self.assertIn([503.0, 99.0], thinned)
        self.assertEqual(probe.thin(rows[:5], 100), [list(r) for r in rows[:5]])

    def test_only_a_loopback_name_is_this_server(self):
        for host in ("127.0.0.1:47620", "localhost:49731", "[::1]:8080", "LOCALHOST"):
            self.assertTrue(probe.local_name(host), host)
        for host in (None, "", "evil.example:47620", "127.0.0.1.evil.example", "10.0.0.5:47620"):
            self.assertFalse(probe.local_name(host), host)


class Probing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.realpath(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def test_a_training_process_on_the_gpu_becomes_a_run_from_its_files(self):
        work = self.path("work")
        ckpt = os.path.join(work, "out", "checkpoint-200")
        os.makedirs(ckpt)
        with open(os.path.join(ckpt, "trainer_state.json"), "w") as f:
            json.dump({"global_step": 200, "max_steps": 1000, "log_history": [
                {"step": 100, "loss": 1.5}, {"step": 200, "loss": 1.1}]}, f)
        with open(os.path.join(ckpt, "adapter_config.json"), "w") as f:
            json.dump({"peft_type": "LORA", "r": 8, "base_model_name_or_path": "meta/llama"}, f)
        log = os.path.join(work, "train.log")
        with open(log, "w") as f:
            f.write(" 25%|##  | 250/1000 [02:00<06:00,  2.08it/s]\n")
        proc = fake_proc(self.dir, 4242, ["/v/bin/python3.12", "train.py", "--output_dir", "out"], work, out=log,
                         start_ticks=0)
        p = probe.Probe(self.path("state"), self.path("runs"), fake_smi(self.dir), proc)
        p.sample(now=2_000_000_000.0)
        gpu = p.gpu()
        self.assertIsNone(gpu["error"])
        self.assertEqual(len(gpu["gpus"]), 2)
        mine = [a for a in gpu["processes"] if a["pid"] == 4242][0]
        self.assertEqual(mine["gpu"], 0)
        runs = p.list()["runs"]
        self.assertEqual(len(runs), 1)
        self.assertEqual(mine["run"], runs[0]["id"])
        run = p.run(runs[0]["id"])
        self.assertEqual(run["name"], "train.py")
        self.assertEqual(run["framework"], "transformers")
        # The progress bar is newer than the checkpoint, so the step is the
        # bar's and the metrics the checkpoint's: each says where it came from.
        self.assertEqual((run["step"], run["total"]), (250, 1000))
        self.assertEqual(run["sources"]["step"], "output")
        self.assertEqual(run["sources"]["points"], "checkpoint")
        self.assertEqual(run["sources"]["rate"], "output")
        self.assertAlmostEqual(run["eta"], 750 / 2.08, places=3)
        self.assertEqual(run["peft"]["r"], 8)
        self.assertEqual([c["step"] for c in run["checkpoints"]], [200])
        self.assertEqual(run["last"], {"loss": 1.1})
        self.assertEqual((run["gpu"], run["gpu_mem"]), (0, 19800.0))
        self.assertIn("250/1000", p.log(run["id"])["text"])
        self.assertEqual(len(p.history(0, 60)["rows"]), 1)

        # The process leaves the GPU: the run has ended, and keeps its numbers,
        # also for a probe started later.
        fake_smi(self.dir, apps="")
        p.sample(now=2_000_000_010.0)
        ended = p.run(run["id"])
        self.assertEqual((ended["state"], ended["step"], ended["eta"]), ("ended", 250, None))
        again = probe.Probe(self.path("state"), self.path("runs"), fake_smi(self.dir, apps=""), proc)
        self.assertEqual(again.run(run["id"])["state"], "ended")

    def test_a_wrapped_run_is_exact_and_is_one_run_with_its_process(self):
        work = self.path("work")
        os.makedirs(work)
        proc = fake_proc(self.dir, 4242, ["/v/bin/python3.12", "train.py"], work)
        folder = self.path("runs", "20261210-abc")
        os.makedirs(folder)
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump({"name": "lora-test", "pid": 4242, "argv": ["python", "train.py"], "cwd": work,
                       "started": 100.0, "framework": "transformers"}, f)
        with open(os.path.join(folder, "metrics.jsonl"), "w") as f:
            f.write(json.dumps({"total": 400, "config": {"model": "meta/llama"}, "peft": {"r": 4}}) + "\n")
            for i in range(1, 5):
                f.write(json.dumps({"step": i * 10, "time": 100.0 + i * 5, "epoch": i / 10, "metrics": {"loss": 2.0 / i}}) + "\n")
            f.write("{cut")
        p = probe.Probe(self.path("state"), self.path("runs"), fake_smi(self.dir), proc)
        p.sample()
        runs = p.list()["runs"]
        self.assertEqual([r["id"] for r in runs], ["w-20261210-abc"])
        run = p.run("w-20261210-abc")
        self.assertEqual((run["step"], run["total"], run["rate"]), (40, 400, 2.0))
        self.assertEqual(run["sources"]["step"], "wrapper")
        self.assertEqual(run["eta"], 180.0)
        self.assertEqual(run["config"], {"model": "meta/llama"})
        self.assertEqual(run["peft"], {"r": 4})
        self.assertEqual(run["gpu"], 0)
        self.assertEqual([a.get("run") for a in p.gpu()["processes"] if a["pid"] == 4242], ["w-20261210-abc"])

        # The one-run view shows the chosen run while it is known, else the newest running one.
        self.assertEqual(p.selected(), "w-20261210-abc")
        self.assertFalse(p.select("nope"))
        shown = p.shown("w-20261210-abc")
        self.assertEqual(shown["points"], 4)
        self.assertEqual(shown["charts"]["loss"][0]["points"][0], [10, 2.0])

        with open(os.path.join(folder, "end.json"), "w") as f:
            json.dump({"time": 130.0, "error": "CUDA out of memory"}, f)
        p.sample()
        run = p.run("w-20261210-abc")
        self.assertEqual((run["state"], run["error"], run["eta"]), ("failed", "CUDA out of memory", None))

    def test_no_gpu_tool_is_said_and_the_probe_goes_on(self):
        p = probe.Probe(self.path("state"), self.path("runs"), self.path("no-such-nvidia-smi"), self.path("proc"))
        p.sample()
        self.assertIn("not installed", p.gpu()["error"])
        self.assertEqual(p.gpu()["gpus"], [])
        fake_smi(self.dir, fail="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.")
        q = probe.Probe(self.path("state2"), self.path("runs"), self.path("nvidia-smi"), self.path("proc"))
        q.sample()
        self.assertIn("couldn't communicate", q.gpu()["error"])


class Serving(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = os.path.realpath(self.tmp.name)
        self.probe = probe.Probe(os.path.join(d, "state"), os.path.join(d, "runs"), fake_smi(d), os.path.join(d, "proc"))
        got = {}
        ready = threading.Event()

        def started(server):
            got["server"] = server
            ready.set()

        threading.Thread(target=probe.serve, args=(self.probe, 0, 0.5, started), daemon=True).start()
        self.assertTrue(ready.wait(5))
        self.server = got["server"]
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]

    def get(self, path, host=None):
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path))
        if host:
            req.add_header("Host", host)
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()

    def test_json_a_stream_and_only_for_a_loopback_name(self):
        deadline = time.time() + 5
        while self.probe.gpu()["at"] is None and time.time() < deadline:
            time.sleep(0.05)
        status, body = self.get("/v1/gpu")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["gpus"]), 2)
        self.assertEqual(json.loads(self.get("/v1/runs")[1])["runs"], [])
        self.assertEqual(json.loads(self.get("/v1/gpu/history?gpu=0&seconds=60")[1])["columns"][0], "t")
        # As through a forward on another port.
        self.assertEqual(self.get("/v1/gpu", host="localhost:49731")[0], 200)
        for path, host, want in [("/v1/gpu", "evil.example", 403), ("/v1/runs/nope", None, 404),
                                 ("/v1/gpu/history?gpu=x", None, 400), ("/../probe.py", None, 404)]:
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.get(path, host)
            self.assertEqual(e.exception.code, want, path)
            e.exception.close()
        # Choosing a run is for this server's own pages only.
        for headers, want in [({"Origin": "https://evil.example"}, 403), ({"Host": "evil.example"}, 403), ({}, 404)]:
            req = urllib.request.Request("http://127.0.0.1:%d/v1/select" % self.port, data=b'{"id": "nope"}', headers=headers)
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(e.exception.code, want, headers)
            e.exception.close()
        self.assertEqual(self.get("/runs.html")[0], 200)
        # Which copy runs is said in the state folder, for its user only; not on the port.
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.get("/v1/about")
        e.exception.close()
        path = probe.running_path(self.probe.state)
        with open(path) as f:
            said = json.load(f)
        self.assertEqual((said["pid"], said["stamp"], said["port"]), (os.getpid(), probe.stamp(), self.port))
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

        with urllib.request.urlopen("http://127.0.0.1:%d/v1/events" % self.port, timeout=5) as r:
            self.assertEqual(r.headers["Content-Type"], "text/event-stream")
            self.assertEqual(r.readline(), b"event: sample\n")
            data = json.loads(r.readline()[len(b"data: "):])
            self.assertEqual(len(data["gpu"]["gpus"]), 2)

    def test_only_a_train_probe_of_this_user_is_taken_for_one(self):
        # This test's own process, the first process, and nonsense are not.
        for pid in (os.getpid(), 1, 0, -5, None, "12", 2 ** 22 + 12345):
            self.assertFalse(probe.is_this_program(pid), pid)
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        self.assertFalse(probe.is_this_program(other.pid))
        # A state folder naming a process that is not a train-probe names nothing.
        with open(probe.running_path(self.probe.state), "w") as f:
            json.dump({"pid": other.pid, "stamp": "old", "port": self.port}, f)
        self.assertIsNone(probe.running(self.probe.state))


if __name__ == "__main__":
    unittest.main()
