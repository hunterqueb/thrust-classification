"""--pretrain-orbit glue shared by both training scripts: fit each model on the SOURCE orbit once, cache
it, and hand it back for fine-tuning on the target orbit's (small) training split.

Cache: gmat/data/<task>/<src>/<P>min-<systems>/weights/Train_<n src trajectories>/<stem>/<model file>,
where <stem> is the target log stem minus its Train_/FT/EvalTest_ tokens -- so a geo and a meo fine-tune
of the same features/window/seed share one LEO model. Every pretraining printout goes to pretrain.txt
in that directory (not .log: the parsers rglob *.log), so the target log is format-identical to a
sweep log and parses with the existing tooling.
"""
import os
import pickle
import re
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

FT_STRIP_RE = re.compile(r"(Train_\d+_|FT[a-z]+\d+_|EvalTest_)")


def ftToken(src_orbit, src_ratio, systems):
    """strAdd token for a fine-tuned run, e.g. FTleo600_. aggregateManuscript._config reads it back."""
    return f"FT{src_orbit}{int(4 * src_ratio * systems)}_"


def sourceDir(task_dir, src_orbit, prop_min, systems, src_ratio, stem):
    return (f"gmat/data/{task_dir}/{src_orbit}/{prop_min}min-{systems}/weights/"
            f"Train_{int(4 * src_ratio * systems)}/{FT_STRIP_RE.sub('', stem)}/")


def pretrained(path, fit, save, load):
    """load(path) if cached; otherwise fit() (stdout -> pretrain.txt), save(obj, tmp) and rename, so an
    interrupted pretraining never leaves a half-written file that a later run would trust. Always
    returns load(path), so a cache hit and a fresh fit hand back the same object."""
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "pretrain.txt"), "a", encoding="utf-8") as f, redirect_stdout(f), redirect_stderr(f):
        if os.path.exists(path):
            print(f"[transfer] cache hit: {os.path.basename(path)}")
        else:
            print(f"\n[transfer] pretraining {os.path.basename(path)}")
            obj = fit()
            save(obj, path + ".tmp")
            os.replace(path + ".tmp", path)
            print(f"[transfer] saved {os.path.basename(path)}")
    return load(path)


def pickleSave(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def pickleLoad(path):
    """Only ever this repo's own cache files (written by pickleSave above)."""
    with open(path, "rb") as f:
        return pickle.load(f)


def biasedRidgeDual(F, Y, W0, alpha):
    """Ridge head pulled toward the source head instead of toward zero, with an unpenalised intercept:
        argmin_{W,b} ||F W + b - Y||^2 + alpha ||W - W0||^2
    Solved in the dual, W = W0 + Fc^T (Fc Fc^T + alpha I)^-1 (Yc - Fc W0) -- an N x N system, cheap
    when the target has far fewer rows than features (the low-data case this exists for). Where the
    target data say nothing (the null space of Fc), W stays at the source head.
    F [N,P], Y [N,C], W0 [P,C] -> (W [P,C], b [C])."""
    F = np.asarray(F, dtype=np.float64)
    Fm, Ym = F.mean(0), Y.mean(0)
    Fc, Yc = F - Fm, Y - Ym
    K = Fc @ Fc.T
    K[np.diag_indices_from(K)] += alpha
    W = W0 + Fc.T @ np.linalg.solve(K, Yc - Fc @ W0)
    return W, Ym - Fm @ W


def _selfTest():
    rng = np.random.default_rng(0)
    F, Y, W0 = rng.normal(size=(20, 50)), rng.normal(size=(20, 3)), rng.normal(size=(50, 3))
    W, b = biasedRidgeDual(F, Y, W0, alpha=2.0)
    # Primal on centred data: (Fc^T Fc + alpha I) W = Fc^T Yc + alpha W0
    Fc, Yc = F - F.mean(0), Y - Y.mean(0)
    Wp = np.linalg.solve(Fc.T @ Fc + 2.0 * np.eye(50), Fc.T @ Yc + 2.0 * W0)
    assert np.allclose(W, Wp) and np.allclose(b, Y.mean(0) - F.mean(0) @ Wp)
    # alpha -> inf keeps the source head
    assert np.allclose(biasedRidgeDual(F, Y, W0, 1e12)[0], W0, atol=1e-6)
    assert (FT_STRIP_RE.sub("", "30min1500SeqData_Energy_J2Energy_OE_Std_Train_60_FTleo600_EvalTest_Seed0")
            == "30min1500SeqData_Energy_J2Energy_OE_Std_Seed0")
    assert FT_STRIP_RE.sub("", "30min1500Train_60_FTleo600_EvalTest_Seed2") == "30min1500Seed2"
    assert ftToken("leo", 0.1, 1500) == "FTleo600_"
    print("transfer.py self-test ok")


if __name__ == "__main__":
    _selfTest()
