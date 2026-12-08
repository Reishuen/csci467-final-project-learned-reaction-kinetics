"""MACE-MP-0 (small) CI-NEB for vacancy hops in cubic BaTiO3 (2x2x2, a from mlip_energies.json). V_O: O hops into a
neighbouring O vacancy (a/sqrt2); V_Ba: Ba hops into a neighbouring Ba vacancy (a). Neutral cells, fixed cell shape.
5 images, fmax 0.1, <= 200 steps (V_Ba rerun). Output: reaction/neb_vacancy.json"""
import json, sys, time
from multiprocessing import Pool
import numpy as np


def one(kind):
    import torch; torch.set_num_threads(1)
    from ase.spacegroup import crystal
    from ase.mep import NEB
    from ase.optimize import FIRE
    from mace.calculators import mace_mp
    calc = mace_mp(model="small", device="cpu", default_dtype="float32")
    a = json.load(open("reaction/mlip_energies.json"))["BaTiO3"]["a"]
    sc = crystal(["Ba", "Ti", "O"], basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221, cellpar=[a] * 3 + [90] * 3).repeat((2, 2, 2))
    sym = "O" if kind == "V_O" else "Ba"
    idx = [i for i, s in enumerate(sc.get_chemical_symbols()) if s == sym]
    p0 = sc.positions[idx[0]]
    d = [np.linalg.norm(sc.get_distance(idx[0], j, mic=True, vector=True)) for j in idx[1:]]
    j = idx[1:][int(np.argmin(d))]
    t0 = time.perf_counter()
    ini = sc.copy(); del ini[j]                         # vacancy at j; atom idx[0] will hop into it
    fin = sc.copy(); fin.positions[idx[0]] = sc.positions[j]; del fin[j]
    for at in (ini, fin):
        at.calc = calc
        FIRE(at, logfile=None).run(fmax=0.05, steps=150)
    images = [ini] + [ini.copy() for _ in range(5)] + [fin]
    for im in images[1:-1]:
        im.calc = calc
    neb = NEB(images, climb=True, allow_shared_calculator=True)
    neb.interpolate(mic=True)
    conv = FIRE(neb, logfile=None).run(fmax=0.1, steps=200)
    e = [im.get_potential_energy() for im in images]
    return dict(kind=kind, Ea=float(max(e) - e[0]), dE=float(e[-1] - e[0]), hop_len=float(min(d)), converged=bool(conv),
                wall_s=time.perf_counter() - t0, n_atoms=len(ini))


if __name__ == "__main__":
    with Pool(1) as p:
        res = p.map(one, ["V_Ba"])
    json.dump(res, open("reaction/neb_vba5.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
