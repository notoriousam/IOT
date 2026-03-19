from pathlib import Path
from scipy.io import loadmat
import numpy as np

MAT_PATH = Path("S:/IOT/paderborn/K001/N09_M07_F10_K001_1.mat")

d = loadmat(MAT_PATH, squeeze_me=True, struct_as_record=False)
k = [kk for kk in d.keys() if not kk.startswith("__")][0]
s = d[k]

def describe(arr, tag):
    if not (isinstance(arr, np.ndarray) and arr.dtype == object):
        print(tag, "not object array")
        return
    print(f"\n{tag} has {arr.size} entries:")
    for i, obj in enumerate(arr.ravel()):
        name = getattr(obj, "Name", None)
        unit = getattr(obj, "Unit", None)
        ras = getattr(obj, "Raster", None)
        data = getattr(obj, "Data", None)
        L = data.size if isinstance(data, np.ndarray) else None
        print(f"  {tag}[{i}]  len={L}  Name={name!r}  Unit={unit!r}  Raster={ras!r}")

describe(getattr(s, "X", None), "X")
describe(getattr(s, "Y", None), "Y")