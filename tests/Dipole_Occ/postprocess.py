import glob
import re
import matplotlib.pyplot as plt
import numpy as np

ex_test = 0.00005
ey_test = 0.00005
ez_test = 0.00005
ex_init = 0.00000
ey_init = 0.00000
ez_init = 0.00000
e_min_rom = 0.00000
e_max_rom = 0.00010
e_num_increment_rom = 2
r_min = 6
r_max = 35

FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def extract_vectors(filepath, predicate):
  vectors = []
  with open(filepath, "r") as f:
    for line in f:
      if predicate(line):
        nums = FLOAT_RE.findall(line)
        if len(nums) >= 3:
          vectors.append(
              np.array([float(nums[0]), float(nums[1]), float(nums[2])])
          )
  return vectors


def rel_err(vec_a, vec_b, denom):
  if denom == 0.0:
    return np.nan
  return np.linalg.norm(vec_a - vec_b) / denom


fix_ref_dipole = None
norm_fix_ref = None
fix_ref_elec = None
norm_fix_elec = None

valid_r = []

# Total dipole moment errors
de_init, de_rom = [], []
fe_init, fe_rom = [], []

# Electronic contribution errors
elec_de_init, elec_de_rom = [], []
elec_fe_init, elec_fe_rom = [], []

for r in range(r_min, r_max + 1):
  ref_filename = f"ref_results_{r}_{ex_test:.5f}_{ey_test:.5f}_{ez_test:.5f}.out"
  ref_files = glob.glob(ref_filename)
  if not ref_files:
    print(f"{ref_filename} not found. Skip.")
    continue

  online_filename = (
      f"online_results_{r}_{ex_test:.5f}_{ey_test:.5f}_{ez_test:.5f}"
      f"_{ex_init:.5f}_{ey_init:.5f}_{ez_init:.5f}"
      f"_{e_min_rom:.5f}_{e_max_rom:.5f}_{e_num_increment_rom}.out"
  )
  online_files = glob.glob(online_filename)
  if not online_files:
    print(f"{online_filename} not found. Skip.")
    continue

  try:
    ref_dipoles = extract_vectors(
        ref_files[0], lambda ln: "Dipole moment" in ln and "Debye" in ln
    )
    online_dipoles = extract_vectors(
        online_files[0], lambda ln: "Dipole moment" in ln and "Debye" in ln
    )

    ref_elecs = extract_vectors(
        ref_files[0], lambda ln: "Electronic contribution to dipole" in ln
    )
    online_elecs = extract_vectors(
        online_files[0], lambda ln: "Electronic contribution to dipole" in ln
    )

    if len(ref_dipoles) < 1 or len(online_dipoles) < 2:
      raise ValueError("Missing expected total dipole moment lines.")
    if len(ref_elecs) < 1 or len(online_elecs) < 2:
      raise ValueError(
          "Missing expected electronic contribution lines (need >=2 in online"
          " file)."
      )

    ref_dipole = ref_dipoles[0]
    init_dipole, rom_dipole = online_dipoles[0], online_dipoles[1]

    ref_elec = ref_elecs[0]
    init_elec, rom_elec = online_elecs[0], online_elecs[1]

    norm_ref = np.linalg.norm(ref_dipole)
    norm_elec = np.linalg.norm(ref_elec)

    if fix_ref_dipole is None:
      fix_ref_dipole = ref_dipole
      norm_fix_ref = norm_ref
    if fix_ref_elec is None:
      fix_ref_elec = ref_elec
      norm_fix_elec = norm_elec

    valid_r.append(r)

    de_init.append(rel_err(ref_dipole, init_dipole, norm_ref))
    de_rom.append(rel_err(ref_dipole, rom_dipole, norm_ref))
    fe_init.append(rel_err(fix_ref_dipole, init_dipole, norm_fix_ref))
    fe_rom.append(rel_err(fix_ref_dipole, rom_dipole, norm_fix_ref))

    elec_de_init.append(rel_err(ref_elec, init_elec, norm_elec))
    elec_de_rom.append(rel_err(ref_elec, rom_elec, norm_elec))
    elec_fe_init.append(rel_err(fix_ref_elec, init_elec, norm_fix_elec))
    elec_fe_rom.append(rel_err(fix_ref_elec, rom_elec, norm_fix_elec))

    print(f"Finish processing r = {r}.")

  except Exception as e:
    print(f"Error processing r = {r} ({e}). Skip.")


def make_plot(x, y_init, y_rom, xlabel, ylabel, title, out_path):
  plt.figure(figsize=(8, 5))
  plt.plot(
      x, y_init, marker="o", linestyle="-", label="Initial vs Reference"
  )
  plt.plot(
      x, y_rom, marker="s", linestyle="--", label="ROM vs Reference"
  )
  plt.xlabel(xlabel, fontsize=12)
  plt.ylabel(ylabel, fontsize=12)
  plt.title(title, fontsize=14)
  plt.xticks(x)
  plt.yscale("log")
  plt.grid(True, which="both", linestyle=":", alpha=0.7)
  plt.legend()
  plt.tight_layout()
  plt.savefig(out_path)
  plt.close()
  print(out_path)


suffix = (
    f"{ex_test:.5f}_{ey_test:.5f}_{ez_test:.5f}"
    f"_{ex_init:.5f}_{ey_init:.5f}_{ez_init:.5f}"
    f"_{e_min_rom:.5f}_{e_max_rom:.5f}_{e_num_increment_rom}.png"
)

make_plot(
    valid_r,
    de_init,
    de_rom,
    "$r$",
    "Relative Norm Difference",
    "Total Dipole: Distance to Dynamic-Rank Reference",
    f"dipole_moments_dynamic_difference_{suffix}",
)
make_plot(
    valid_r,
    fe_init,
    fe_rom,
    "$r$",
    "Relative Norm Difference",
    "Total Dipole: Distance to Fixed-Rank Reference",
    f"dipole_moments_fixed_difference_{suffix}",
)
make_plot(
    valid_r,
    elec_de_init,
    elec_de_rom,
    "$r$",
    "Relative Norm Difference",
    "Electronic Dipole: Distance to Dynamic-Rank Reference",
    f"electronic_dipole_dynamic_difference_{suffix}",
)
make_plot(
    valid_r,
    elec_fe_init,
    elec_fe_rom,
    "$r$",
    "Relative Norm Difference",
    "Electronic Dipole: Distance to Fixed-Rank Reference",
    f"electronic_dipole_fixed_difference_{suffix}",
)
