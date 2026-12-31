# Tampere drone recordings

`hops/*.hops.json` are hop sequences extracted with `python -m scripts.extract_hops` from

> M. Vuorenmaa, J. Marin, M. Heino, M. Turunen, T. Riihonen, *Radio-Frequency Control and
> Video Signal Recordings of Drones*, Zenodo, record 4264467.
> https://zenodo.org/records/4264467

The recordings are licensed under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/), and the
extracted sequences are a modified form of them: bursts were detected, assigned to channels
and time slots, and everything else was discarded. `experiments/exp47_tampere_recordings.py`
needs only these files.

The recordings themselves (8.6 GB) are not in the repository. To extract again, put the
`.bin` files in this directory.
