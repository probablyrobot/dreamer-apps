# train-probe

What the GPUs of a machine are doing, and the training runs on them. The
`gpu`, `train-runs` and `train-run` apps read from it. It is a program,
not an app: it has no `app.toml`.

```sh
python3 probe.py            # http://127.0.0.1:47620
```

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

## Read it

| Path | Answers |
| --- | --- |
| `/v1/gpu` | The GPUs and the processes on them now, or `error` with why there are none |
| `/v1/gpu/history?gpu=0&seconds=900` | One GPU's samples, thinned to 600 rows with peaks kept |
| `/v1/runs` | Every run, running ones first |
| `/v1/runs/ID` | One run: progress, metric points, checkpoints, config |
| `/v1/runs/ID/log` | The end of the run's output |
| `/v1/events` | A server-sent event stream: a `sample` event after every sample |

## Tests

```sh
python3 -m unittest discover -s train-probe/tests
```

They run anywhere: `nvidia-smi` and `/proc` are stand-ins.
