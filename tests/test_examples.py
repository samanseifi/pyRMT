"""The example in examples/ (printed in docs/user_manual.tex) runs and behaves physically."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_released_disc_runs_and_relaxes():
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(ROOT, "examples", "released_disc.py"), "32", "0.3"],
                       capture_output=True, text=True, env=env, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stderr
    rows = [l for l in r.stdout.splitlines() if l.startswith("t =")]
    D = [float(l.split("deformation D")[1].split()[0]) for l in rows]
    A = [float(l.split("area")[1].split()[0]) for l in rows]
    assert D[-1] < D[0]                                  # the stretched disc recoils
    assert abs(A[-1] / A[0] - 1) < 2e-2                  # and keeps its area
