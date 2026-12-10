# Training run

One training run: the run chosen in `train-runs`, else the newest running
one. It needs `train-probe` installed beside it.

```sh
dream app launch probablyrobot.train-run
```

- Its state, framework, base model, PEFT method and rank, and its GPU.
- Progress: step of total, the rate, and the time left, as far as the
  run reports them. A run that reports no total has no bar.
- Reward, loss, learning rate, and other metrics as charts over steps,
  one at a time: Left and Right turn to the next.
- Where each number was read from (the wrapper, a checkpoint,
  TensorBoard, the output): they differ in how fresh they are. A run not
  started with `train-wrap` is only as fresh as its checkpoints and
  logging.
- Checkpoints saved, and the newest line of its output.

`p` swaps the view for the web page, which adds hover values, an
optional smoothing of the loss (an exponential moving average, α = 0.3),
the configuration, and a longer piece of the output. Open
`/run.html?id=ID` for a run that stays while another is chosen.

Keys: Left and Right the next chart, `p` page, `q` quit.
