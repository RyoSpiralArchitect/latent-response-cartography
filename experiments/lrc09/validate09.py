"""Challenge the independent replay on invented worlds before measuring trained model outputs."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit09
import audit_fits09 as fits
import plan09 as p
import power09 as sim
import score09
import space09


def fixture(space, words, name, seed):
    pool, (top, begins, apart), stages, keys = sim.world(
        np.random.default_rng([209, seed]), space, words, **sim.WORLDS[name]
    )
    # Permute for a distinct, synthetic BOS match.
    perm = np.roll(np.arange(len(pool)), 3)
    d = SimpleNamespace(
        ids=pool.tolist(),
        words=list(map(str, pool)),
        labels=[list(map(str, top)), list(map(str, top[perm]))],
        tops=[top.tolist(), top[perm].tolist()],
        begins=[begins.tolist(), begins[perm].tolist()],
        js=[apart.tolist(), apart[np.ix_(perm, perm)].tolist()],
        cos=[v.tolist() for v in space.closeness(pool)],
        places=space.strong(pool).tolist(),
        keys=space.strong(keys.reshape(-1)).reshape(-1, 2, 30).tolist(),
    )
    out = []
    for i, (half, close) in enumerate(stages):
        own = np.median(half, axis=2, keepdims=True) + np.array([1.0, -1.0])
        output = [
            (k, c, int(w), float((k + c + j) % 7) / 10, j % 3 == 1, j % 2 == 0)
            for k, kw in enumerate(keys[i])
            for c in range(2)
            for j, w in enumerate([*pool, *kw])
        ]
        out.append(
            SimpleNamespace(
                half=half.tolist(),
                close=close.tolist(),
                own=own.tolist(),
                output=output,
            )
        )
    return d, *out


def test(space, words, name, seed):
    d, f, c = fixture(space, words, name, seed)
    lock, maps = score09.fit_find(d, f)
    first = audit09.replay_find(d, f, lock)
    out = dict(seed=seed, n=len(d.ids), gate=first["gate"], max_error=first["error"])
    if maps is None:
        return out
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        score09.write_maps(path, maps)
        error = audit09.map_file(path, first["weights"])
        maps = score09.read_maps(path, len(d.ids))
    result, _, _ = score09.confirm(d, f, c, lock, maps)
    err = audit09.replay_confirm(d, c, lock, first, result)
    ref = sim.once(np.random.default_rng([209, seed]), space, words, **sim.WORLDS[name])
    p.need(lock["pick"]["best"] == ref["best"], "map against power09")
    if result["gate"]["go on"]:
        p.need(result["read"] == ref["read"], "verdict against power09")
        err = max(err, fits.check(result["found"], score09.plain(ref["found"])))
    out.update(max_error=max(error, err), map=lock["pick"]["best"], read=result["read"])
    return out


if __name__ == "__main__":
    space = space09.Space(Path(sys.argv[1]))
    words = sim.stock(sys.argv[2])["free"]
    rows = {}
    for i, name in enumerate(
        sys.argv[4:] or ["few", "redrawn", "one", "words100", "outside", "nearline"]
    ):
        rows[name] = test(space, words, name, 1000 + i)
        print(name, rows[name], flush=True)
    p.save(sys.argv[3], rows)
