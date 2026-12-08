"""MACE-MP-0 (small) relaxation of the six Ba-Ti-O phases (Materials Project lowest-energy structures) and comparison
of reaction energies from BaO + TiO2 against MP DFT formation energies. Output: reaction/phases.json
Per-cation quantities: phase Ba_x Ti_(1-x) O_(2-x), x = Ba/(Ba+Ti)."""
import json
from ase.io import read
from ase.filters import ExpCellFilter
from ase.optimize import BFGS
from mace.calculators import mace_mp

calc = mace_mp(model="small", device="cpu", default_dtype="float64")
mp = json.load(open("reaction/mp_reference.json"))
out = {}
for f in ["BaO", "TiO2", "Ba2TiO4", "BaTiO3", "BaTi2O5", "BaTi4O9"]:
    at = read(f"reaction/structures/{f}.cif")
    at.calc = calc
    BFGS(ExpCellFilter(at), logfile=None).run(fmax=0.03, steps=300)
    sym = at.get_chemical_symbols()
    nba, nti = sym.count("Ba"), sym.count("Ti")
    ncat = nba + nti
    out[f] = dict(x=nba / ncat, E_cation=at.get_potential_energy() / ncat, V_cation=at.get_volume() / ncat * 1e-30,
                  atoms_per_cation=len(at) / ncat, ef_atom_dft=mp[f]["ef_atom"], mp_id=mp[f]["mp_id"])
# reaction energy from the end members, per atom, MLIP vs DFT (DFT via formation energies per atom)
for f, d in out.items():
    x = d["x"]
    for src, key in (("mlip", "E_cation"), ("dft", None)):
        if src == "mlip":
            e_mix = x * out["BaO"]["E_cation"] + (1 - x) * out["TiO2"]["E_cation"]
            d["dE_rxn_atom_mlip"] = (d["E_cation"] - e_mix) / d["atoms_per_cation"]
        else:
            ef = lambda g: out[g]["ef_atom_dft"] * out[g]["atoms_per_cation"]          # per cation
            e_mix = x * ef("BaO") + (1 - x) * ef("TiO2")
            d["dE_rxn_atom_dft"] = (ef(f) - e_mix) / d["atoms_per_cation"]
json.dump(out, open("reaction/phases.json", "w"), indent=1)
print(f"{'phase':9s} {'x':>5s} {'MLIP eV/at':>11s} {'DFT eV/at':>10s}")
for f, d in sorted(out.items(), key=lambda kv: -kv[1]["x"]):
    print(f"{f:9s} {d['x']:5.2f} {d['dE_rxn_atom_mlip']:11.3f} {d['dE_rxn_atom_dft']:10.3f}")
