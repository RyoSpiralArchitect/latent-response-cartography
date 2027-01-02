"""The fixed inputs and two matched paths in the plane of the example keys."""

import math
import torch as t
import plan as q
from plan import a, old, require
import measure_reuse as prev

m = prev.m
TOL = 1e-11


class Plane:
    def __init__(self, known, truth, anc, weights, radius):
        self.v = known[0]
        self.anc = anc
        self.R = radius
        self.u, self.turn = [
            t.tensor(weights[k], dtype=t.float64) @ known[1:] for k in ("read", "turn")
        ]
        self.d, self.e = truth[:2] @ known[1:]
        self.active = bool(self.u.any())
        self.err = max(
            abs(float(self.u @ self.turn)),
            abs(float(self.turn.norm()) - int(self.active)),
        )
        self.vals = None
        if not self.active:
            require(not bool(self.turn.any()), "zero")
            return
        alpha = float(self.u @ self.d)
        self.b = float(self.u @ self.e)
        rem = self.u - alpha * self.d - self.b * self.e
        length = float(rem.norm())
        require(length > 1e-8, "projection degeneracy")
        self.n = rem / length
        base = t.stack([self.d, self.e, self.n])
        residuals = known[1:] - (known[1:] @ base.T) @ base
        j = int(residuals.norm(dim=1).argmax())
        self.w = residuals[j] / residuals[j].norm()
        basis = t.stack([self.v, self.d, self.e, self.n, self.w])
        self.orth = math.sqrt(1 - self.b**2)
        phi = math.atan2(alpha, length)
        self.vals = [alpha, self.b, length, j, phi]
        self.err = max(
            self.err,
            float((basis @ basis.T - t.eye(5)).abs().amax()),
            float((self.u - self.line("aim", phi)).norm()),
            abs(float(self.u.norm()) - 1),
        )
        require(self.err < TOL, "basis")

    def line(self, path, phase):
        if path == "turn":
            return self.turn
        if path not in ("aim", "sham"):
            return self.u
        axis = self.d if path == "aim" else self.w
        return self.b * self.e + self.orth * (
            math.cos(phase) * self.n + math.sin(phase) * axis
        )

    def point(self, path, tick):
        if not self.active:
            return t.stack([self.R * self.v] * 2)
        M, H, phase = q.geometry(path, tick)
        u = self.line(path, phase)
        return t.stack([self.R * (M * self.v + s * H * u) for s in (1, -1)])

    def validate(self, path, ticks, points):
        params = t.tensor([q.geometry(path, tick) for tick in ticks], dtype=t.float64)
        M, H, phase = params.T
        if not self.active:
            M = t.ones_like(M)
            H = t.zeros_like(H)
        mid = (points[:, 0] + points[:, 1]) / (2 * self.R)
        half = (points[:, 0] - points[:, 1]) / (2 * self.R)
        err = [
            self.err,
            float((mid - M[:, None] * self.v).norm(dim=1).max()),
            float((half.norm(dim=1) - H).abs().max()),
            float((points.norm(dim=2) / self.R - t.hypot(H, M)[:, None]).abs().max()),
        ]
        if self.active and path in ("aim", "sham"):
            target = self.orth * phase.sin() if path == "aim" else 0
            err.extend(
                (
                    float((half @ self.d - H * target).abs().max()),
                    float((half @ self.e - H * self.b).abs().max()),
                )
            )
        else:
            err.append(
                float(
                    (half - H[:, None] * self.line(path, 0.0) if self.active else half)
                    .norm(dim=1)
                    .max()
                )
            )
        require(all(0 <= x < TOL for x in err), "input placement")
        return max(err)


def planes(acts, radius, width=512):
    digest = m.vector_hash()
    target = old.privileged()
    for i in a.GROUPS:
        basis, truth, anc, err = prev.geometry(i, radius, digest, width)
        require(truth[0].tolist() == target[i], "truth")
        pc = Plane(basis, truth, anc, acts[i], radius)
        pc.err = max(pc.err, err)
        yield i, pc
    require(width != 512 or digest.hexdigest() == old.GEOMETRY, "source geometry")


def materialize(acts, items):
    """Hash each unique planned grid within a group, before loading the model."""
    import json

    radius = json.loads((a.HERE / "vectors.json").read_bytes())["radius"]
    digest = m.vector_hash()
    results = {}
    vals = []
    err = 0.0
    for i, pc in planes(acts, radius):
        vals.append(pc.vals)
        results[i] = pc
        m.update(digest, pc.anc)
        for path in q.PATHS:
            deep = any(
                lab.deep(path)
                for style in q.STYLES
                for f in range(q.FRAMES[style])
                for lab in items[i, style, f]
            )
            ticks = q.GUARD if deep else q.GRID
            x = t.stack([pc.point(path, j) for j in ticks])
            err = max(err, pc.validate(path, ticks, x))
            m.update(digest, x)
    return results, dict(
        radius=radius, vector_sha256=digest.hexdigest(), geometry=err, projection=vals
    )
