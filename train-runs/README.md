# Training runs

The training runs on the machine it runs on, running ones first. It needs
`train-probe` installed beside it.

```sh
dream app install https://github.com/probablyrobot/dreamer-apps --app train-probe --app train-runs --app train-run
dream app launch probablyrobot.train-runs
```

Each line is a run: its state, how far it is, its loss, the time left,
how long it has run, and its name. A Python process on a GPU is listed
by itself, with what its checkpoints and output say; a run started with
`train-wrap` reports every step.

Up and Down (or `k` and `j`) move, and Enter chooses the run: the
`train-run` app, in a pane of its own, then shows it. The chosen run is
marked `>`. A click chooses too.

Keys: Enter show the run, `p` the web page, `q` quit.
