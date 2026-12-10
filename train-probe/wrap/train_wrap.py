"""What train-wrap puts inside a training process: one line per logged
step, written to the run's folder for train-probe to read.

Started by `train-wrap`, the hooks for transformers and Lightning are
added by themselves (sitecustomize.py). A hand-written loop calls `log`:

    from train_wrap import log, start
    start(total=1000, model="my-model", lr=3e-4)   # optional
    for step in range(1000):
        ...
        log(step, loss=loss.item(), lr=scheduler.get_last_lr()[0])

Outside train-wrap these do nothing, so the calls can stay in the script.
Nothing here may stop a training: every failure is written to
`hook-errors.log` in the run's folder, once per place, and swallowed.
"""

import json
import math
import os
import time
import traceback

RUN_ENV = "TRAIN_WRAP_RUN"
_failed = set()


def folder():
    """The run's folder, or None when not started by train-wrap."""
    path = os.environ.get(RUN_ENV)
    return path if path and os.path.isdir(path) else None


def failed(where):
    """Remember a failure of ours; never raise."""
    try:
        if where in _failed:
            return
        _failed.add(where)
        run = folder()
        if run:
            with open(os.path.join(run, "hook-errors.log"), "a") as f:
                f.write("%s %s\n%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), where, traceback.format_exc()))
    except Exception:
        pass


def plain(value, depth=0):
    """A value as JSON can hold it, or None: numbers, strings, booleans, and
    short lists and dicts of them. A tensor with one element is its number."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if depth < 2 and isinstance(value, (list, tuple, set)) and len(value) <= 64:
        return [plain(v, depth + 1) for v in (sorted(value, key=str) if isinstance(value, set) else value)]
    if depth < 2 and isinstance(value, dict) and len(value) <= 64:
        return {str(k): plain(v, depth + 1) for k, v in value.items()}
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return plain(item(), depth)
        except Exception:
            return None
    if hasattr(value, "value") and isinstance(getattr(value, "value"), (str, int, float)):
        return value.value  # an enum
    return None


def numbers(values):
    """The finite numbers among `values`, by name."""
    out = {}
    for name, v in (values or {}).items():
        v = plain(v)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[str(name)] = v
    return out


def write(line):
    """Append one line to the run's metrics. Whole lines only: a reader
    never sees half of one from this process."""
    run = folder()
    if not run:
        return
    try:
        data = json.dumps(line, allow_nan=False) + "\n"
        with open(os.path.join(run, "metrics.jsonl"), "a") as f:
            f.write(data)
    except Exception:
        failed("write")


def start(total=None, framework=None, out_dir=None, peft=None, **config):
    """Say what the run is: its total of steps and its configuration."""
    line = {"pid": os.getpid(), "time": time.time()}
    if isinstance(total, (int, float)) and math.isfinite(total) and total > 0:
        line["total"] = int(total)
    if framework:
        line["framework"] = framework
    if out_dir:
        line["out_dir"] = os.path.abspath(str(out_dir))
    if peft:
        line["peft"] = plain(peft)
    config = {k: plain(v) for k, v in config.items()}
    config = {k: v for k, v in config.items() if v is not None}
    if config:
        line["config"] = config
    write(line)


def log(step, epoch=None, **metrics):
    """One logged step: its number and its metrics."""
    try:
        got = numbers(metrics)
        if not got:
            return
        line = {"step": int(step), "time": time.time(), "metrics": got}
        epoch = plain(epoch)
        if isinstance(epoch, (int, float)):
            line["epoch"] = epoch
        write(line)
    except Exception:
        failed("log")


# --- transformers ---------------------------------------------------------

ARGS = ["learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps", "num_train_epochs", "max_steps",
        "lr_scheduler_type", "warmup_steps", "warmup_ratio", "weight_decay", "optim", "seed", "fp16", "bf16",
        "logging_steps", "save_steps", "eval_steps"]
PEFT = ["peft_type", "task_type", "base_model_name_or_path", "r", "lora_alpha", "lora_dropout", "target_modules",
        "use_dora", "use_rslora"]


def peft_of(model):
    """The first adapter's shape, when the model is a PEFT one."""
    configs = getattr(model, "peft_config", None)
    if not isinstance(configs, dict) or not configs:
        return None
    cfg = next(iter(configs.values()))
    got = {name: plain(getattr(cfg, name, None)) for name in PEFT}
    return {k: v for k, v in got.items() if v is not None} or None


def model_name(model):
    cfg = getattr(model, "config", None)
    name = getattr(cfg, "_name_or_path", None) or getattr(cfg, "name_or_path", None)
    return name if isinstance(name, str) and name else None


def patch_transformers(module):
    """Every `transformers.Trainer` gets a callback that writes its logs."""
    from transformers.trainer_callback import TrainerCallback

    class Wrapped(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            try:
                if not getattr(state, "is_world_process_zero", True):
                    return
                config = {name: getattr(args, name, None) for name in ARGS}
                if config.get("max_steps") is not None and config["max_steps"] <= 0:
                    config.pop("max_steps")
                start(total=getattr(state, "max_steps", None), framework="transformers",
                      out_dir=getattr(args, "output_dir", None), peft=peft_of(model), model=model_name(model), **config)
            except Exception:
                failed("transformers.on_train_begin")

        def on_log(self, args, state, control, logs=None, **kwargs):
            try:
                if getattr(state, "is_world_process_zero", True):
                    got = dict(logs or {})
                    epoch = got.pop("epoch", getattr(state, "epoch", None))
                    log(getattr(state, "global_step", 0), epoch=epoch, **got)
            except Exception:
                failed("transformers.on_log")

    Trainer = module.Trainer
    if getattr(Trainer, "_train_wrap", False):
        return
    init = Trainer.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        try:
            self.add_callback(Wrapped())
        except Exception:
            failed("transformers.add_callback")

    Trainer.__init__ = __init__
    Trainer._train_wrap = True


# --- Lightning ------------------------------------------------------------

def patch_lightning(module):
    """Every Lightning `Trainer` gets a callback that writes what it logs."""
    base = __import__(module.__name__.rsplit(".trainer.trainer", 1)[0] + ".callbacks", fromlist=["Callback"]).Callback

    class Wrapped(base):
        def on_train_start(self, trainer, pl_module):
            try:
                if not getattr(trainer, "is_global_zero", True):
                    return
                total = getattr(trainer, "estimated_stepping_batches", None)
                hparams = plain(dict(getattr(pl_module, "hparams", None) or {})) or {}
                start(total=total if isinstance(total, (int, float)) else None, framework="lightning",
                      out_dir=getattr(trainer, "default_root_dir", None), model=type(pl_module).__name__,
                      max_epochs=getattr(trainer, "max_epochs", None), **{k: v for k, v in hparams.items() if k != "model"})
            except Exception:
                failed("lightning.on_train_start")

        def _write(self, trainer):
            if getattr(trainer, "is_global_zero", True) and not getattr(trainer, "sanity_checking", False):
                log(getattr(trainer, "global_step", 0), epoch=getattr(trainer, "current_epoch", None),
                    **dict(getattr(trainer, "callback_metrics", None) or {}))

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            try:
                every = getattr(trainer, "log_every_n_steps", 50) or 50
                if getattr(trainer, "global_step", 0) % every == 0:
                    self._write(trainer)
            except Exception:
                failed("lightning.on_train_batch_end")

        def on_validation_end(self, trainer, pl_module):
            try:
                self._write(trainer)
            except Exception:
                failed("lightning.on_validation_end")

    Trainer = module.Trainer
    if getattr(Trainer, "_train_wrap", False):
        return
    init = Trainer.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        try:
            self.callbacks.append(Wrapped())
        except Exception:
            failed("lightning.callbacks")

    Trainer.__init__ = __init__
    Trainer._train_wrap = True


PATCHES = {
    "transformers.trainer": patch_transformers,
    "lightning.pytorch.trainer.trainer": patch_lightning,
    "pytorch_lightning.trainer.trainer": patch_lightning,
}


def install():
    """Patch each trainer as its module is imported. The import itself is
    the library's own: only what runs after it is ours, and guarded."""
    import importlib.abc
    import sys

    class Loader(importlib.abc.Loader):
        def __init__(self, inner, patch):
            self.inner, self.patch = inner, patch

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            try:
                self.patch(module)
            except Exception:
                failed("patch %s" % module.__name__)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = PATCHES.get(name)
            if patch is None:
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = Loader(spec.loader, patch)
                    return spec
            return None

    if not any(type(f).__name__ == "Finder" and type(f).__module__ == __name__ for f in sys.meta_path):
        sys.meta_path.insert(0, Finder())
    # Already imported (a notebook, an embedding program): patch now.
    for name, patch in PATCHES.items():
        if name in sys.modules:
            try:
                patch(sys.modules[name])
            except Exception:
                failed("patch %s" % name)
