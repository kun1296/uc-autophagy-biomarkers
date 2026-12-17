"""
Probe the structure of a CELLxGENE .h5ad file so the downstream analysis
can bind to the correct obs columns / gene-name field.
Read-only: does not modify the data.
"""
import sys
import h5py

path = sys.argv[1] if len(sys.argv) > 1 else "data/ibd_uc.h5ad"

HUB = ["S100A8", "USP30", "CHMP4B", "SNX30", "BAG3"]


def decode(x):
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return x


def read_series(group, key):
    """Read an obs/var column that may be a plain dataset or a categorical group."""
    obj = group[key]
    if isinstance(obj, h5py.Dataset):
        return [decode(v) for v in obj[:]]
    # categorical: has codes + categories
    codes = obj["codes"][:]
    cats = [decode(v) for v in obj["categories"][:]]
    return [cats[c] if 0 <= c < len(cats) else None for c in codes]


with h5py.File(path, "r") as f:
    print("=== TOP LEVEL ===")
    print(list(f.keys()))
    print("X type:", type(f["X"]).__name__)
    if isinstance(f["X"], h5py.Dataset):
        print("X shape:", f["X"].shape, "dtype:", f["X"].dtype)
    else:
        print("X group keys:", list(f["X"].keys()))
        print("X shape attr:", f["X"].attrs.get("shape"))

    print("\n=== obs columns ===")
    print(list(f["obs"].keys()))
    for key in f["obs"].keys():
        obj = f["obs"][key]
        if isinstance(obj, h5py.Dataset) and obj.ndim == 1 and obj.size < 30:
            print(f"  {key}: {[decode(v) for v in obj[:]]}")
        elif isinstance(obj, h5py.Group):
            cats = obj.get("categories")
            if cats is not None:
                vals = [decode(v) for v in cats[:]]
                print(f"  {key} (categorical, {len(vals)}): {vals[:12]}")

    print("\n=== var columns ===")
    print(list(f["var"].keys()))
    # gene names live in _index or feature_name
    for cand in ["_index", "feature_name", "feature_id", "gene_name", "gene_symbol"]:
        if cand in f["var"]:
            names = read_series(f["var"], cand)
            print(f"  {cand}: n={len(names)}, first={names[:8]}")
            hits = {g: (names.index(g) if g in names else None) for g in HUB}
            print(f"  HUB hits in {cand}: {hits}")
            break

    print("\n=== obsm ===")
    print(list(f["obsm"].keys()))
    for key in f["obsm"].keys():
        d = f["obsm"][key]
        print(f"  {key}: shape={d.shape}")

    print("\n=== uns ===")
    print(list(f["uns"].keys()) if "uns" in f else "none")
