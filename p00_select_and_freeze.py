"""Step 0 of the replication, run before any replication recording was processed (see replication/PROTOCOL.md).
`freeze` fits the one-feature model to the 16 discovery sessions -> replication/frozen_model.json
`inventory` lists channel counts and immobile time of every probe -> replication/inventory.csv
            (needs the LFP file, and labels/neon for all 699 probes; only the probes used in the paper are shipped here)
Both outputs are included and need not be made again. Without --write, `freeze` only compares its result with the stored model."""
import json, sys
import numpy as np, pandas as pd
from common_lzc import HERE, LFPACK_FILE, SCORES_NEON
from p01_extract_laminar_bridge import LFPackReader, parse_cortical_layer, PILOT_PROBES
R = HERE / "replication"


def freeze():
    from p05_revised_analysis import load
    from p02_analyze_bridge import fit_predict_universal
    S = load(); out = {}
    for t in ("lzc12", "lzc4", "slope", "bip12", "pnorm"):
        X = [s["X"]["cv_all"][s["still"]][:, None] for s in S] + [np.array([[0.], [1.]])]; y = [s["y"][t][s["still"]] for s in S] + [np.zeros(2)]
        p, _ = fit_predict_universal(X, y, list(range(len(S))), len(S)); out[t] = dict(intercept=float(p[0]), slope=float(p[1] - p[0]))
    d = dict(predictor="z(cv_all) over post-task epochs, clipped +-5", outcome="z over post-task epochs", fit_on=[s["e"] for s in S], mice=sorted({s["mouse"] for s in S}), coef=out)
    if "--write" in sys.argv: (R / "frozen_model.json").write_text(json.dumps(d, indent=1))
    old = json.loads((R / "frozen_model.json").read_text())["coef"]; print("max difference from the stored model:", max(abs(old[t][k] - out[t][k]) for t in out for k in out[t]))


def inventory():
    from iblatlas.regions import BrainRegions
    br = BrainRegions(); used = {p[1] for p in PILOT_PROBES}; rows = []
    for f in sorted(SCORES_NEON.glob("*.npz")):
        sr = LFPackReader(LFPACK_FILE, recording=f.stem); c = sr.channels; aid = np.asarray(c["atlas_id"]); lay = np.array([parse_cortical_layer(a) for a in c["acronym"]])
        g = (np.asarray(c["labels"]) == 0) & (br.id2acronym(aid, mapping="Cosmos") == "Isocortex"); Z = np.load(f); post = Z["t"] > float(Z["t_eng_end"]); still = post & ~Z["moving"].astype(bool)
        u, n = np.unique(br.id2acronym(aid[g], mapping="Beryl") if g.any() else np.array([""]), return_counts=True)
        rows.append(dict(pid=f.stem, n_ctx=int(g.sum()), n_sup=int((g & np.isin(lay, ["L1", "L23"])).sum()), area=u[n.argmax()], post=int(post.sum()), still=int(still.sum()), nrem=int((post & (Z["labels"] == 2)).sum()), used=f.stem in used)); sr.close()
    pd.DataFrame(rows).to_csv(R / "inventory_new.csv", index=False)


if __name__ == "__main__": {"freeze": freeze, "inventory": inventory}[sys.argv[1]]()
