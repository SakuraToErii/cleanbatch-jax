# Vendored mjbatch

This is a copy of https://github.com/kevinzakka/mjbatch, kept inside this repository so that
cleanbatch builds against a source tree we control: upstream moves slowly, and cleanbatch
needs two changes upstream does not have (`post_constraint` and `legacy`, see below).

* Upstream release copied: `v0.1.4` (Apache-2.0; upgraded from `v0.1.2` / `713f5cf`, adding
  macOS `_setjmp`/`_longjmp`, spinning caller-as-worker-0 `ThreadPool`, Windows DLL loading, and
  batched `rays`/`jac` queries).
* Local change 1, `post_constraint=True` on `Batch`: calls `mj_rnePostConstraint` after the
  last substep of a step. Without it `cfrc_ext`/`cacc` are never computed (they are not part
  of MuJoCo's integration state), which is what gymnasium's `do_simulation` needs for
  Humanoid, HumanoidStandup and Ant's force-carrying observations. This one is also commit
  `8c9f57e` in the `~/Develop/mjbatch` checkout.
* Local change 2, `legacy=True` on `Batch`: dm_control's `legacy_step` sequence, `mj_step2` for
  the substep the previous call's sync started, `mj_step` for the rest, `mj_step1` to sync
  again -- which is what leaves the position and velocity dependent fields (kinematics,
  qfrc_bias/passive, efc, position and velocity sensors) in sync with the *new* state, where
  plain `mj_step` leaves them one substep behind. That trailing sync is also why the first
  `mj_step2` consumes the *previous* call's data, so the implementation recomputes that sync
  (`mj_step1` at `Written(i)`, the state the previous call ended in -- not at the state row,
  which since 0.1.2 already holds pending writes made through a float64 field view) before the
  pending field writes land, per simulation: the
  thread pool keeps a simulation on its slice but lets an idle worker steal it, and a stolen
  simulation reading a stranger's mass matrix and bias is off by 3.9e-2 in `qpos` after a
  single substep (measured; it can also go unstable). Recomputing makes the result independent
  of the worker, and reproduces dm_control's cheetah reset, whose 200-step settle follows a
  state write with no re-sync. (dm_control's reset forward runs with actuation disabled;
  mjbatch's does not, which is a no-op for every suite model -- they use `motor` actuators and
  `ctrl` is 0 at reset.) This one lives only here so far.
* Local change 3, zeroing `cacc`/`cfrc_int`/`cfrc_ext` before `mj_forward` in `Op::Forward` when
  `post_constraint=True`: `mj_forward` does not recompute post-constraint forces, so without
  clearing them a worker thread whose `mjData` previously stepped another simulation can leak
  stale `cfrc_ext` into a freshly reset simulation's initial observation.
* Built against `mujoco==4.1.0` (`pyproject.toml` build-system and runtime dependency aligned).
* Both changes live in `src/mjbatch/csrc/batch.h`, `csrc/bindings.cpp` and the Python wrapper
  `src/mjbatch/__init__.py` -- the wrapper matters: `mjbatch.Batch` is a Python subclass with
  its own `__init__`, so a keyword added only to the C++ is invisible from Python.

## Merging an upstream update

`~/Develop/mjbatch` carries an unpushed local commit (`post_constraint`), so take the pristine
trees from git objects instead of its working tree, and apply upstream's own diff onto the
vendored copy. This is how 0.1.1 -> 0.1.2 was merged:

```bash
git -C ~/Develop/mjbatch fetch origin && git -C ~/Develop/mjbatch log --oneline HEAD..origin/main
git -C ~/Develop/mjbatch diff <pinned> origin/main -- pyproject.toml src > /tmp/upstream.patch
git apply --reject --directory=vendor/mjbatch /tmp/upstream.patch     # then resolve any *.rej by hand
git -C ~/Develop/mjbatch archive origin/main | tar -x -C /tmp/mjb-new
diff -ru /tmp/mjb-new/src vendor/mjbatch/src              # must show only the local changes above
uv sync --reinstall-package mjbatch && uv run pytest      # then upstream's own tests, too:
(cd /tmp/mjb-new && uv run --project <cleanbatch> pytest tests)
```

Both local changes sit next to code upstream rewrites (`RunSim`, the `bind` docstring), which is
where the 0.1.2 merge conflicted -- only in the docstrings. The docstrings apply by hand; the C++
merged cleanly but **not harmlessly**: anything that assumes what `State(i)` holds when a
simulation is restored has to be re-read against upstream's change (0.1.2 made native-dtype field
views alias the state rows, which moved the `legacy` recompute onto `Written(i)`). The full test
suite is what found that, so run it before trusting a clean merge.

## Rebuilding after editing the C++

Same as any compiled extension: edit, rebuild, then run.

```bash
uv sync --reinstall-package mjbatch     # rebuild + reinstall
```

`uv build --wheel -o dist` inside `vendor/mjbatch` also works and is the fastest way to check
that a change compiles in isolation. `cleanbatch/README.md` has the measured timings.
