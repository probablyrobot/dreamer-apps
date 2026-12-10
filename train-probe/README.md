# train-probe

What the GPUs of a machine are doing, and the training runs on them. The
GPU and training apps read from it and show its pages, so install it
with them. Its own view says only that it runs and what it sees.

```sh
python3 probe.py            # http://127.0.0.1:47620
```

You rarely start it yourself: an app that needs it starts it when nothing
answers on its port, and it keeps running after the app's pane closes, so
its history has no gaps. After an update of this app, the next app to
start replaces the running collector with the new one; the history is on
disk and is kept. Which process to replace is read from `running.json` in
the state folder, which only you can write, and the process is checked to
be a train-probe of yours first: never from what answers on the port. Its output goes to `probe.log` beside the history. `TRAIN_PROBE_PORT` moves it and the apps to another port.

`apps.py` holds the apps' views (`python3 probe.py app gpu`), and `web/`
their pages. Every page comes from this one port. That is what lets a
page open from another machine through Dreamer's forward, which carries
one port: a page that fetched from a second port would reach the wrong
machine.

It needs Python 3.9 or later and `nvidia-smi`, and nothing else. It
listens on 127.0.0.1 only, and answers only requests that name the
loopback (`localhost`, `127.0.0.1`, `[::1]`, on any port, so a forward
from another machine works).

It only reads. It never signals, attaches to, or changes a run.

## What it finds

| From | What | How fresh |
| --- | --- | --- |
| `nvidia-smi` | Per GPU: utilisation, memory, temperature, power, fan. Per process: memory | Each sample (2 s) |
| `/proc` | A GPU process's command, directory, start, and the file its output goes to | Each sample |
| `train-wrap` | Every logged step, the config, the end | Each logged step |
| `checkpoint-N/trainer_state.json` | Step, total, loss, learning rate, eval metrics (transformers) | Each saved checkpoint |
| `checkpoint-N/adapter_config.json` | PEFT method, rank, alpha, target modules | Each saved checkpoint |
| `events.out.tfevents.*` | Scalars (TensorBoard) | As the run flushes them |
| `metrics.csv` | Metrics (Lightning's CSV logger) | As the run flushes them |
| `wandb-summary.json` | The step (wandb, also offline) | As wandb writes it |
| The run's output file | The last progress bar (step, total, rate) and logged values | Each sample |

A Python process holding GPU memory is taken for a run. Its files are
looked for in the folder its `--output_dir` (or `--output-dir`,
`--default_root_dir`, `--save_dir`, `--output`) names, else under its
working directory, three folders deep, and only files changed since it
started count. Each number of a run says which source it came from
(`sources`), since they differ in freshness. A value a source does not
report is `null`, never zero.

A run whose process is gone is kept as `ended` with its last numbers.
GPU samples are kept for seven days, in `history.db` under
`~/.local/state/train-probe/`.

## train-wrap: every step of a new run

A run found by itself is only as fresh as its checkpoints and logging.
Started through `train-wrap`, a run reports every logged step, its
configuration, and how it ended, with no change to the training script:

```sh
train-wrap python train.py --output_dir out/lora-r16
train-wrap --name lora-r16 accelerate launch train.py
```

`train-wrap` is the file of that name in this folder. Put it on your
`PATH` once, as a link, so it keeps finding its hooks beside it:

```sh
ln -s "$(dream config-dir)/apps/probablyrobot.train-probe/train-wrap" ~/.local/bin/train-wrap
```

- **The command runs as it would without it:** the same terminal, input
  and exit status. On a terminal, a copy of what it prints is kept for
  the run's page.
- **transformers, Lightning and stable-baselines3** are hooked when
  their module is imported (a `sitecustomize.py` on `PYTHONPATH`, which then
  runs the environment's own, if it has one). PEFT, TRL's `SFTTrainer`
  and anything else built on `transformers.Trainer` are covered by that.
  The callback writes what the trainer logs, at the trainer's own
  logging interval, from the main process only. It also says what tells
  the run's kind: the trainer's class (TRL's `DPOTrainer` and
  `GRPOTrainer` are `transformers.Trainer`s), whether the model was
  loaded pretrained, its adapters and quantization, how many of its
  parameters are trained, and the size of the dataset. A
  stable-baselines3 algorithm reports its timesteps and what it logs
  (`rollout/ep_rew_mean` and the rest).
- **A hand-written loop** calls one function. Outside `train-wrap` it
  does nothing, so the call can stay in the script:

  ```python
  from train_wrap import log, start
  start(total=1000, model="my-model", lr=3e-4)   # optional
  log(step, loss=loss.item(), lr=lr)
  ```

- **It cannot stop a training.** Every hook is guarded: a failure is
  written to `hook-errors.log` in the run's folder and the run goes on.
  If the run's folder cannot be made, the command runs unrecorded.
- **What it writes**, in `~/.local/state/train-runs/RUN/`: `meta.json`
  (name, command, directory, start), `metrics.jsonl` (the configuration,
  then a line per logged step), `output.log` (on a terminal), and
  `end.json` (the exit status, and why it failed). A value that is not a
  finite number is left out.

The unit tests use stand-ins with the parts of the libraries'
interfaces the hooks use. The real libraries were tried by hand on an
RTX 3090 Ti with the scripts in `examples/` (torch 2.15, transformers
5.27, peft 0.22, lightning 2.6, stable-baselines3 2.9):

```sh
train-wrap python examples/tiny_lora.py       # a few minutes of LoRA tuning on a 0.5B model
train-wrap python examples/tiny_lightning.py  # a minute of Lightning, from scratch
train-wrap python examples/tiny_ppo.py        # a minute of PPO on the CPU
python examples/tiny_lora.py > run.log        # without the wrapper: found by its files
```

Lightning says nothing of what a run is for or whether its model was
pretrained, so a Lightning run has no kind unless its metrics or command
line tell.

## Read it

| Path | Answers |
| --- | --- |
| `/v1/gpu` | The GPUs and the processes on them now, or `error` with why there are none |
| `/v1/gpu/history?gpu=0&seconds=900` | One GPU's samples, thinned to 600 rows with peaks kept |
| `/v1/runs` | Every run, running ones first, and `selected` |
| `/v1/runs/ID` | One run: progress, its lines by chart (`loss`, `lr`, `other`), checkpoints, config. `selected` for `ID` is the run chosen |
| `/v1/runs/ID/log` | The end of the run's output |
| `POST /v1/select` `{"id": ID}` | Choose the run the one-run view shows. The only thing that can be changed, and only by this server's own pages |
| `/v1/events` | A server-sent event stream: a `sample` event after every sample |

### What kind of run it is

Each run has a `kind`: whether a model is trained from scratch or an
existing one tuned, how, and what for. The apps show it in words, such
as `tuning with QLoRA (4-bit, r=16), supervised` or `training from
scratch, reinforcement learning (PPO)`.

| Part | Values | Read from, best first |
| --- | --- | --- |
| `stage` | `tuning`, `training from scratch`, `continuing`; `, resumed` when started from a checkpoint | The hook: a model loaded from a hub or a folder has a name, one made from a config has none. Else: an adapter, or a base model named on the command line, means tuning |
| `method` | `full fine-tuning`, `LoRA`, `QLoRA`, `DoRA`, and PEFT's other methods | The hook (the model's PEFT config; `bits` when its weights are loaded in 4 or 8 bits); `adapter_config.json`; `lora`, `qlora`, `load_in_4bit` on the command line |
| `aim` | `supervised`, `preference tuning (DPO)` and its relatives, `reinforcement learning (GRPO)`, `(PPO)`, …, `reward model` | The hook (the trainer's class); the names of the metrics (`rewards/chosen` is preference tuning, `rollout/ep_rew_mean` is RL); the command line |
| `trainable`, `total`, `examples` | Parameters trained and in all, and the size of the dataset | The hook only |

A part that nothing tells is `null`, and left out of the words: a run is
never called something on a guess. A run that reports rewards has a
reward chart, shown before its loss, and the list shows its reward in
place of a loss.

The run chosen is kept in `selected` beside the history. With none
chosen, or when the chosen one is no longer known, it is the newest
running run, else the newest.

A metric goes on the loss chart when its name holds `loss` or
`perplexity`, on the reward chart when it holds `reward`, `return` or
`ep_rew`, on the learning-rate chart when it is `lr` or
`learning_rate`, and on the third chart otherwise. Runtimes, samples per
second, `epoch` and `total_flos` are not drawn.

## Pages

`/gpu.html`, `/runs.html`, and `/run.html` (the chosen run; `?id=ID`
for one that stays).

## Tests

```sh
python3 -m unittest discover -s train-probe/tests
dream app test train-probe
```

They run anywhere: `nvidia-smi` and `/proc` are stand-ins.
