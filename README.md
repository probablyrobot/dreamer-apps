# Dreamer demo apps

Apps for the [Dreamer](https://github.com/probablyrobot/dreamer) terminal.
Each folder with an `app.toml` is one app.

| Folder | App | What it is |
| --- | --- | --- |
| `sidebar/` | `local.sidebar` | A narrow pinned pane: stock tickers, weather, and model spend |
| `fx/` | `local.fx` | Live exchange rates: a board of pairs, a chart, and the majors against each other |
| `fx-news/` | `local.fx-news` | News and the economic calendar for the pair selected in `fx`; needs `fx` installed |
| `deyta-training/` | `local.deyta-training` | A window that follows Deyta training runs: progress, curves, evaluation, GPU and cost |

## Install

With Dreamer 0.19 or later, straight from the repository:

```sh
dream app install https://github.com/probablyrobot/dreamer-demo-apps --all       # every app
dream app install https://github.com/probablyrobot/dreamer-demo-apps --app fx    # one of them
dream app update                                                                 # later: take what changed here
```

Dreamer fetches with your own git and its credentials, and
lists what each app asks for and what it runs, and asks before installing.
`sh install.sh [NAME...]` does the same from a checkout.

With an earlier Dreamer, clone the repository and install a folder:
`dream app install fx`.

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

The apps keep their own settings outside this repository, in
`~/.config/dreamer-sidebar/` and `~/.config/dreamer-fx/`, written with
defaults the first time each runs. Keys and tokens never go in a package.
