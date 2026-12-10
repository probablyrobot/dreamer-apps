"""train-wrap, end to end: the command, the hooks inside the process, and
what train-probe then reads. The libraries are stand-ins with the parts
of transformers' and Lightning's interfaces the hooks use, so the tests
run where neither is installed.
"""

import json
import os
import pty
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import probe  # noqa: E402

WRAP = os.path.join(HERE, "..", "train-wrap")

FAKES = {
    "transformers/__init__.py": "from .trainer import Trainer\n",
    "transformers/trainer_callback.py": "class TrainerCallback:\n    pass\n",
    "transformers/trainer.py": """
        import os
        from .trainer_callback import TrainerCallback

        class State:
            def __init__(self):
                self.global_step, self.max_steps, self.epoch, self.is_world_process_zero = 0, 30, 0.0, True

        class Trainer:
            def __init__(self, model=None, args=None):
                self.model, self.args, self.callbacks = model, args, []
            def add_callback(self, cb):
                if os.environ.get("FAKE_BREAK"):
                    raise RuntimeError("no callbacks today")
                self.callbacks.append(cb)
            def train(self):
                state = State()
                for cb in self.callbacks:
                    cb.on_train_begin(self.args, state, None, model=self.model)
                for step in (10, 20, 30):
                    state.global_step, state.epoch = step, step / 30
                    logs = {"loss": 3.0 / step, "learning_rate": 1e-4, "epoch": state.epoch, "note": "text is left out"}
                    for cb in self.callbacks:
                        cb.on_log(self.args, state, None, logs=logs)
                for cb in self.callbacks:
                    cb.on_log(self.args, state, None, logs={"eval_loss": 0.5, "eval_runtime": 1.5, "bad": float("nan")})
    """,
    "stable_baselines3/__init__.py": "from .ppo import PPO\n",
    "stable_baselines3/common/__init__.py": "",
    "stable_baselines3/common/logger.py": """
        class Logger:
            def __init__(self): self.name_to_value, self.dumped = {}, []
            def record(self, k, v): self.name_to_value[k] = v
            def dump(self, step=0):
                self.dumped.append(step)
                self.name_to_value = {}
    """,
    "stable_baselines3/common/base_class.py": """
        from .logger import Logger

        class BaseAlgorithm:
            def __init__(self, policy, env, learning_rate=3e-4):
                self.policy, self.env, self.learning_rate = policy, env, learning_rate
                self.num_timesteps, self.logger, self.gamma = 0, Logger(), 0.99
            def _setup_learn(self, total_timesteps, callback=None, reset_num_timesteps=True):
                self._total_timesteps = total_timesteps
                return total_timesteps, callback
    """,
    "stable_baselines3/ppo.py": """
        from .common.base_class import BaseAlgorithm

        class PPO(BaseAlgorithm):
            # As in the library: each algorithm has a learn of its own, which begins with _setup_learn.
            def learn(self, total_timesteps, reset_num_timesteps=True):
                total_timesteps, _ = self._setup_learn(total_timesteps, None, reset_num_timesteps)
                for n in range(1, 4):
                    self.num_timesteps += total_timesteps // 3
                    self.logger.record("rollout/ep_rew_mean", 10.0 * n)
                    self.logger.record("train/value_loss", 1.0 / n)
                    self.logger.dump(step=self.num_timesteps)
                return self
    """,
    "lightning/__init__.py": "",
    "lightning/pytorch/__init__.py": "from .trainer.trainer import Trainer\nfrom .callbacks import Callback\n",
    "lightning/pytorch/callbacks.py": "class Callback:\n    pass\n",
    "lightning/pytorch/trainer/__init__.py": "",
    "lightning/pytorch/trainer/trainer.py": """
        class Scalar:
            def __init__(self, v): self.v = v
            def item(self): return self.v

        class Trainer:
            def __init__(self, max_epochs=1, log_every_n_steps=5):
                self.callbacks, self.max_epochs, self.log_every_n_steps = [], max_epochs, log_every_n_steps
                self.is_global_zero, self.sanity_checking = True, False
                self.global_step, self.current_epoch, self.callback_metrics = 0, 0, {}
                self.estimated_stepping_batches, self.default_root_dir = 20, "."
            def fit(self, module):
                for cb in self.callbacks:
                    cb.on_train_start(self, module)
                for step in range(1, 21):
                    self.global_step = step
                    self.callback_metrics = {"train_loss": Scalar(2.0 / step)}
                    for cb in self.callbacks:
                        cb.on_train_batch_end(self, module, None, None, step)
                self.callback_metrics["val_loss"] = Scalar(0.25)
                for cb in self.callbacks:
                    cb.on_validation_end(self, module)
    """,
}

TRANSFORMERS_RUN = """
    import sys
    from transformers import Trainer

    class Config: _name_or_path = "tiny/model"
    class Lora:
        peft_type, r, lora_alpha, target_modules = "LORA", 8, 16, {"v_proj", "q_proj"}
    class Model:
        config = Config()
        peft_config = {"default": Lora()}
    class Args:
        learning_rate, per_device_train_batch_size, max_steps, output_dir = 1e-4, 4, 30, sys.argv[1]

    Trainer(model=Model(), args=Args()).train()
    print("trained")
"""

QLORA_RUN = """
    from transformers import Trainer

    class Weight:
        def __init__(self, n, trained): self.n, self.requires_grad = n, trained
        def numel(self): return self.n
    class Config: _name_or_path = "tiny/model"
    class Lora:
        peft_type, r = "LORA", 16
    class Model:
        config, peft_config, is_loaded_in_4bit = Config(), {"default": Lora()}, True
        def parameters(self): return [Weight(990, False), Weight(10, True)]
    class Args:
        output_dir = "."
    class SFTTrainer(Trainer):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.train_dataset = range(500)

    SFTTrainer(model=Model(), args=Args()).train()
"""

SCRATCH_RUN = """
    from transformers import Trainer
    class Config: _name_or_path = ""
    class Model:
        config = Config()
    class Args:
        output_dir = "."
    Trainer(model=Model(), args=Args()).train()
"""

SB3_RUN = """
    from stable_baselines3 import PPO
    class Policy: pass
    model = PPO(Policy(), None).learn(total_timesteps=300)
    print(model.logger.dumped)
"""

LIGHTNING_RUN = """
    from lightning.pytorch import Trainer
    class Module:
        hparams = {"lr": 3e-4, "hidden": 64}
    Trainer().fit(Module())
"""

PLAIN_RUN = """
    from train_wrap import log, start
    start(total=3, model="hand-made", lr=0.1)
    for step in range(1, 4):
        log(step, loss=1.0 / step, skipped="words")
    log(4)
"""


class Wrapping(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = os.path.realpath(self.tmp.name)
        self.libs = os.path.join(self.dir, "libs")
        for name, text in FAKES.items():
            path = os.path.join(self.libs, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(textwrap.dedent(text))
        self.env = dict(os.environ, XDG_STATE_HOME=os.path.join(self.dir, "state"), PYTHONPATH=self.libs)
        self.env.pop("TRAIN_WRAP_RUN", None)

    def script(self, text, name="train.py"):
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write(textwrap.dedent(text))
        return path

    def wrap(self, *argv, **env):
        return subprocess.run([sys.executable, WRAP] + list(argv), env=dict(self.env, **env), cwd=self.dir,
                              capture_output=True, text=True, timeout=60)

    def run_folder(self):
        runs = os.path.join(self.dir, "state", "train-runs")
        (only,) = os.listdir(runs)
        return os.path.join(runs, only)

    def lines(self):
        with open(os.path.join(self.run_folder(), "metrics.jsonl")) as f:
            return [json.loads(l) for l in f]

    def test_a_transformers_run_writes_its_config_and_every_logged_step(self):
        out = os.path.join(self.dir, "out")
        os.makedirs(os.path.join(out, "checkpoint-20"))
        done = self.wrap("--name", "tiny-lora", sys.executable, self.script(TRANSFORMERS_RUN), out)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "trained"), done.stderr)
        first, *steps = self.lines()
        self.assertEqual((first["total"], first["framework"], first["out_dir"]), (30, "transformers", out))
        self.assertEqual(first["config"], {"learning_rate": 1e-4, "per_device_train_batch_size": 4, "max_steps": 30, "model": "tiny/model"})
        self.assertEqual(first["peft"], {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]})
        self.assertEqual(first["kind"], {"trainer": "Trainer", "pretrained": True, "full": False})
        self.assertEqual([s["step"] for s in steps], [10, 20, 30, 30])
        self.assertEqual(steps[0]["metrics"], {"loss": 0.3, "learning_rate": 1e-4})
        self.assertAlmostEqual(steps[0]["epoch"], 1 / 3)
        # Not a number, or not finite: left out, never written as something else.
        self.assertEqual(steps[3]["metrics"], {"eval_loss": 0.5, "eval_runtime": 1.5})
        self.assertFalse(os.path.exists(os.path.join(self.run_folder(), "hook-errors.log")))
        with open(os.path.join(self.run_folder(), "end.json")) as f:
            end = json.load(f)
        self.assertEqual((end["status"], end["error"]), (0, None))

        # And train-probe reads it as one exact run.
        run = probe.finish(probe.wrapped_run(self.run_folder()))
        self.assertEqual((run["name"], run["state"], run["step"], run["total"]), ("tiny-lora", "finished", 30, 30))
        self.assertEqual(run["pid"], first["pid"])
        self.assertEqual(run["peft"]["r"], 8)
        self.assertEqual(run["config"]["model"], "tiny/model")
        self.assertEqual([c["step"] for c in run["checkpoints"]], [20])
        self.assertEqual(run["sources"]["step"], "wrapper")
        self.assertEqual(run["last"]["eval_loss"], 0.5)
        self.assertEqual(run["kind"]["label"], "tuning with LoRA (r=8), supervised")
        self.assertEqual(run["kind"]["base"], "tiny/model")

    def test_the_hook_tells_qlora_from_lora_and_tuning_from_training(self):
        # The dataset is set after the trainer's own __init__, as subclasses do: its size is read when known.
        done = self.wrap(sys.executable, self.script(QLORA_RUN, "sft.py"))
        self.assertEqual(done.returncode, 0, done.stderr)
        first = self.lines()[0]
        self.assertEqual(first["kind"], {"trainer": "SFTTrainer", "pretrained": True, "full": False, "bits": 4, "trainable": 10, "total": 1000})
        run = probe.finish(probe.wrapped_run(self.run_folder()))
        self.assertEqual(run["kind"]["label"], "tuning with QLoRA (4-bit, r=16), supervised")
        self.assertEqual((run["kind"]["trainable"], run["kind"]["total"]), (10, 1000))
        self.assertFalse(os.path.exists(os.path.join(self.run_folder(), "hook-errors.log")))

    def test_a_model_made_from_a_config_is_training_from_scratch(self):
        done = self.wrap(sys.executable, self.script(SCRATCH_RUN, "pretrain.py"))
        self.assertEqual(done.returncode, 0, done.stderr)
        run = probe.finish(probe.wrapped_run(self.run_folder()))
        self.assertEqual(run["kind"]["label"], "training from scratch, supervised")
        self.assertIsNone(run["kind"]["base"])

    def test_a_stable_baselines3_run_reports_its_rewards_by_timestep(self):
        done = self.wrap(sys.executable, self.script(SB3_RUN, "ppo_cartpole.py"))
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "[100, 200, 300]"), done.stderr)
        first, *steps = self.lines()
        self.assertEqual((first["total"], first["framework"]), (300, "stable-baselines3"))
        self.assertEqual(first["kind"], {"trainer": "PPO", "rl_from_scratch": True})
        self.assertEqual(first["config"], {"model": "Policy", "learning_rate": 3e-4, "gamma": 0.99})
        self.assertEqual([(s["step"], s["metrics"]["rollout/ep_rew_mean"]) for s in steps], [(100, 10.0), (200, 20.0), (300, 30.0)])
        run = probe.finish(probe.wrapped_run(self.run_folder()))
        self.assertEqual(run["kind"]["label"], "training from scratch, reinforcement learning (PPO)")
        self.assertEqual((run["step"], run["total"]), (300, 300))
        self.assertEqual(probe.charts_of(run["points"])["reward"][0]["name"], "rollout/ep_rew_mean")

    def test_a_lightning_run_writes_at_its_logging_interval_and_after_validation(self):
        done = self.wrap(sys.executable, self.script(LIGHTNING_RUN, "fit.py"))
        self.assertEqual(done.returncode, 0, done.stderr)
        first, *steps = self.lines()
        self.assertEqual((first["total"], first["framework"]), (20, "lightning"))
        self.assertEqual(first["config"], {"model": "Module", "max_epochs": 1, "lr": 3e-4, "hidden": 64})
        self.assertEqual([s["step"] for s in steps], [5, 10, 15, 20, 20])
        self.assertEqual(steps[0]["metrics"], {"train_loss": 0.4})
        self.assertEqual(steps[4]["metrics"], {"train_loss": 0.1, "val_loss": 0.25})
        run = probe.finish(probe.wrapped_run(self.run_folder()))
        self.assertEqual(run["name"], "fit")
        # Lightning trains anything: what its hook cannot tell is not said.
        self.assertEqual((run["kind"]["label"], run["kind"]["stage"], run["kind"]["aim"]), ("", None, None))

    def test_a_hand_written_loop_logs_with_one_call_and_nothing_without_the_wrapper(self):
        script = self.script(PLAIN_RUN)
        done = self.wrap(sys.executable, script)
        self.assertEqual(done.returncode, 0, done.stderr)
        first, *steps = self.lines()
        self.assertEqual((first["total"], first["config"]), (3, {"model": "hand-made", "lr": 0.1}))
        self.assertEqual([(s["step"], s["metrics"]) for s in steps], [(1, {"loss": 1.0}), (2, {"loss": 0.5}), (3, {"loss": 1 / 3})])
        # The same script outside train-wrap: the calls do nothing.
        bare = subprocess.run([sys.executable, script], capture_output=True, text=True,
                              env=dict(self.env, PYTHONPATH=os.path.join(HERE, "..", "wrap")))
        self.assertEqual((bare.returncode, bare.stderr), (0, ""))
        self.assertEqual(len(os.listdir(os.path.join(self.dir, "state", "train-runs"))), 1)

    def test_a_hook_that_fails_does_not_stop_the_training(self):
        done = self.wrap(sys.executable, self.script(TRANSFORMERS_RUN), self.dir, FAKE_BREAK="1")
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "trained"), done.stderr)
        with open(os.path.join(self.run_folder(), "hook-errors.log")) as f:
            said = f.read()
        self.assertIn("transformers.add_callback", said)
        self.assertIn("no callbacks today", said)
        self.assertFalse(os.path.exists(os.path.join(self.run_folder(), "metrics.jsonl")))
        # The run is still known, from what the command itself said.
        self.assertEqual(probe.wrapped_run(self.run_folder())["state"], "finished")

    def test_the_commands_exit_status_is_its_own_and_a_failure_is_recorded(self):
        done = self.wrap(sys.executable, "-c", "import sys; print('going'); sys.exit(3)")
        self.assertEqual((done.returncode, done.stdout.strip()), (3, "going"))
        run = probe.wrapped_run(self.run_folder())
        self.assertEqual((run["state"], run["error"]), ("failed", "exited with status 3"))

    def test_a_command_killed_by_a_signal_says_which(self):
        done = self.wrap(sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)")
        self.assertEqual(done.returncode, 137)
        self.assertEqual(probe.wrapped_run(self.run_folder())["error"], "killed by SIGKILL")

    def test_a_command_that_is_not_there_and_no_command(self):
        done = self.wrap("no-such-program-anywhere")
        self.assertEqual(done.returncode, 127)
        self.assertIn("no-such-program-anywhere", done.stderr)
        self.assertEqual(self.wrap().returncode, 1)
        self.assertEqual(self.wrap("--help").returncode, 0)

    def test_the_environments_own_sitecustomize_still_runs(self):
        with open(os.path.join(self.libs, "sitecustomize.py"), "w") as f:
            f.write("import os\nos.environ['THEIRS_RAN'] = 'yes'\n")
        done = self.wrap(sys.executable, "-c", "import os; print(os.environ.get('THEIRS_RAN'), bool(os.environ.get('TRAIN_WRAP_RUN')))")
        self.assertEqual(done.stdout.strip(), "yes True", done.stderr)

    def test_on_a_terminal_the_output_is_shown_and_kept(self):
        code = "import sys; print('is a terminal:', sys.stdout.isatty()); print('step 1/2\\rstep 2/2')"
        pid, master = pty.fork()
        if pid == 0:
            os.execve(sys.executable, [sys.executable, WRAP, "--name", "on-tty", sys.executable, "-c", code], self.env)
        shown = b""
        while True:
            try:
                data = os.read(master, 4096)
            except OSError:
                break
            if not data:
                break
            shown += data
        self.assertEqual(os.waitpid(pid, 0)[1], 0)
        self.assertIn(b"is a terminal: True", shown)
        with open(os.path.join(self.run_folder(), "output.log"), "rb") as f:
            kept = f.read()
        self.assertIn(b"is a terminal: True", kept)
        run = probe.wrapped_run(self.run_folder())
        self.assertEqual((run["name"], run["state"]), ("on-tty", "finished"))
        self.assertIsInstance(run["pid"], int)
        # A redrawn line is read as its last drawing.
        self.assertIn("step 2/2", probe.tail(run["log"]))
        self.assertNotIn("step 1/2", probe.tail(run["log"]))


if __name__ == "__main__":
    unittest.main()
