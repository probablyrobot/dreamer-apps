# Dreamer apps

Apps for the [Dreamer](https://github.com/probablyrobot/dreamer) terminal.
Each folder with an `app.toml` is one app.

| Folder | App | What it is |
| --- | --- | --- |
| `sidebar/` | `probablyrobot.sidebar` | A narrow pinned pane: stock tickers, weather, and model spend |
| `fx/` | `probablyrobot.fx` | Live exchange rates: a board of pairs, a chart, and the majors against each other |
| `train-probe/` | `probablyrobot.train-probe` | For a machine with a GPU: collects what its GPUs and training runs are doing; the apps below read from it |
| `gpu/` | `probablyrobot.gpu` | The GPUs of the machine it runs on: utilisation, memory, temperature, power and the processes on them; needs `train-probe` installed |
| `train-runs/` | `probablyrobot.train-runs` | The training runs on the machine: state, how far, loss, time left; needs `train-probe` installed |
| `train-run/` | `probablyrobot.train-run` | One training run: progress, loss and learning-rate curves, checkpoints, output; needs `train-probe` installed |
| `fx-news/` | `probablyrobot.fx-news` | News and the economic calendar for the pair selected in `fx`; needs `fx` installed |

## Install

With Dreamer 0.19 or later, straight from the repository:

```sh
dream app install https://github.com/probablyrobot/dreamer-apps             # choose, app by app
dream app install https://github.com/probablyrobot/dreamer-apps --app fx    # one of them
dream app install https://github.com/probablyrobot/dreamer-apps --all       # every app
dream app update                                                            # later: take what changed here
```

Dreamer fetches with your own git and its credentials. It lists what each
app asks for and what it runs, and asks before installing; nothing here is
installed unless you say so. `sh install.sh [NAME...]` does the same from a
checkout.

Installing only makes an app available. Nothing opens, and nothing is
pinned: where an app shows is your choice.

```sh
dream app launch probablyrobot.fx                # in a tab of its own
dream app launch probablyrobot.fx --beside %3    # beside a pane
```

To keep one at the side of every window, pin it in `dreamer.yaml`
(`pinned:`), as the sidebar is meant to be.

With an earlier Dreamer, clone the repository and install a folder:
`dream app install fx`.

## A training layout

`workspaces/training.yaml` opens a session for a machine with a GPU: a
shell on the left, for an agent harness or the training itself, and on
the right the GPUs, the runs, and the run chosen. A second window shows
the same as web pages.

```sh
dream app install https://github.com/probablyrobot/dreamer-apps \
  --app train-probe --app gpu --app train-runs --app train-run
dream workspace up workspaces/training.yaml     # from a checkout
```

From another machine, connect the GPU host (`dream hosts connect NAME`)
and open its `training` session there. The apps' own views read the same
through the connection; their web pages are drawn by the desktop you sit
at, through a forward to the host's loopback.

## Work on an app

```sh
dream app check fx              # validate it
dream app test fx               # replay its fixtures
dream app install fx            # install this folder (raise `version` in app.toml first)
```

Raise `version` in an app's `app.toml` with every change you commit:
a version names one exact set of files, and `dream app update` refuses a
changed app whose version did not move.

## Settings

Each app keeps what you chose in it in a settings folder of its own,
`app-settings/<app id>/` in Dreamer's configuration directory, written
with defaults the first time it runs. Dreamer versions that folder with
the rest of your environment, so `dream env` saves it and brings it to
your other machines. (Before Dreamer 0.20 the settings are in
`~/.config/dreamer-sidebar/` and `~/.config/dreamer-fx/`; they move by
themselves.) Keys and tokens never go in a package or in a settings file:
an app reads them from your shell by name.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). uPlot, bundled
in `train-probe/web/vendor/`, keeps its MIT license
([LICENSE](train-probe/web/vendor/LICENSE)).
