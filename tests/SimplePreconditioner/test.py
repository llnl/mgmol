#!/usr/bin/env python
import sys
import os
import subprocess
import string
from itertools import islice

print("Test Preconditioner (simple)...")

nargs=len(sys.argv)

mpicmd = sys.argv[1]+" "+sys.argv[2]+" "+sys.argv[3]
for i in range(4,nargs-4):
  mpicmd = mpicmd + " "+sys.argv[i]
print("MPI run command: {}".format(mpicmd))

exe = sys.argv[nargs-4]
inp = sys.argv[nargs-3]
coords = sys.argv[nargs-2]
print("coordinates file: %s"%coords)

#create links to potentials files
dst = 'pseudo.Si_ONCV_PBE_SG15'
src = sys.argv[nargs-1] + '/' + dst

if not os.path.exists(dst):
  print("Create link to %s"%dst)
  os.symlink(src, dst)

#run mgmol
command = "{} {} -c {} -i {}".format(mpicmd,exe,inp,coords)
print("Run command: {}".format(command))
output = subprocess.check_output(command,shell=True)

os.remove(dst)

#analyse mgmol standard output
lines=output.splitlines()

convergence = False
excited_ev = 0.193
for i, line in enumerate(lines):
  if line.count(b'DavidsonSolver') and line.count(b'convergence'):
    print(line)
    convergence=True

  if convergence:
    #check one excited eigenvalue
    if line.count(b'Eigenvalues'):
      #read second line of eigenvalues
      next_line = lines[i + 2 : i + 3]
      print(next_line)
      for i in next_line:
        #extract last eigenvalue in line
        a = eval(i.split()[-1])
        print("Eigenvalue 19 = {}".format(a))
        if abs(a-excited_ev) > 1.e-3:
          print("Expected excited eigenvalue to be {}".format(excited_ev))
          sys.exit(1)
      break

if not convergence:
  print("DavidsonSolver did not converge")
  sys.exit(1)

#check forces are below tolerance
tol = 5.e-5
nf = 8
found_forces = False
count = 0
for line in lines:
  if line.count(b'%%'):
    print(line)
  if line.count(b'##'):
    words=line.split()
    if len(words)==8:
      print(line)
      found_forces = True
      count = count + 1
      for i in range(5,8):
        if abs(eval(words[i]))>tol:
          sys.exit(1)
  if count == nf:
    break

if count != nf:
  print("{} forces not found".format(nf))
  sys.exit(1)

sys.exit(0)
