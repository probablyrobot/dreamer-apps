# GPU

The GPUs of the machine it runs on. It needs `train-probe` installed
beside it, and an NVIDIA GPU with `nvidia-smi`.

```sh
dream app install https://github.com/probablyrobot/dreamer-apps --app train-probe --app gpu
dream app launch probablyrobot.gpu
```

- **The view:** per GPU, utilisation and memory as gauges, temperature,
  power and fan, a chart of the last ten minutes, and the processes on
  it, largest first. A training run is marked `[run]`. It is drawn from
  Dreamer's own components, so it reads the same in the desktop, in a
  plain terminal, and in a window on another machine.
- **The page:** `p` swaps the view for a web page with a chart for each
  reading over 15 minutes to 7 days, hover values, and the processes.
  The choice is kept in the app's settings. In a terminal the page shows
  only its address; press `p` again.
- **What it does not report is not drawn.** A GPU that gives no
  utilisation or power says so; nothing is shown as zero.
- **Stale.** When train-probe stops answering, the last reading stays
  with `stale:` and why, and the app starts it again.

Keys: `p` page, `r` read again, `q` quit.

To look at the page from another machine without the app, open
`http://localhost:47620/gpu.html` in a web pane of a window on the GPU
host.
