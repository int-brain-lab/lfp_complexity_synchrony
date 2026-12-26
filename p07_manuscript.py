"""Step 7 (revision): write and compile report/laminar_bridge_report.{tex,pdf}.
Every <<expr>> in the template is evaluated on the result files, so no result is typed by hand."""
import json, re, shutil, subprocess
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from p01_extract_laminar_bridge import RESULTS, HERE
from p05_revised_analysis import MOUSE, MODELS

J = json.loads((RESULTS / "rev_stats.json").read_text()); M = J["models"]; V = J["validity"]; X = J["states"]
Q = pd.read_csv(RESULTS / "rev_models.csv"); Y = pd.read_csv(RESULTS / "rev_layers_yield.csv").set_index("e"); K = pd.read_csv(RESULTS / "rev_csd.csv")
meta = pd.read_csv(RESULTS / "pilot_probes_meta.csv").set_index("eid8"); val = pd.read_csv(RESULTS / "rev_validity.csv").set_index("e"); U = pd.read_csv(RESULTS / "up_state_latencies.csv").pivot(index="eid8", columns="layer", values="half_lat_ms")
f2 = lambda x, d=2: f"{x:.{d}f}".replace("-", "$-$")
m = lambda t, k="spikes", c="r2", s="still": M[f"{t}|{s}|{k}"][c]
med = lambda d, n=2: f2(d["median_sess"], n)
ci = lambda d, n=2: f"95\\% CI {f2(d['ci'][0], n)} to {f2(d['ci'][1], n)}"
def p(d):
    q = d["p"] if isinstance(d, dict) else d
    return r"$p<0.001$" if q < .001 else f"$p={q:.3f}$" if q < .1 else f"$p={q:.2f}$"
pos = lambda d: f"{d['n_pos']}/{d['n_sess']}"
neg = lambda d: f"{d['n_sess'] - d['n_pos']}/{d['n_sess']}"
full = lambda d, n=2: f"{med(d, n)} ({ci(d, n)}; {p(d)})"
sess = lambda e, k="spikes": f2(float(Q[(Q.e == e) & (Q.model == k) & (Q.cv == "mouse") & (Q.scope == "still") & (Q.target == "lzc12")].r2.iloc[0]))
rem = pd.read_csv(RESULTS / "rev_states.csv"); rem = rem[rem.e.isin(rem[rem.state == "rem"].e)].pivot_table(index=["feature", "e"], columns="state", values="v")
SL = pd.read_csv(RESULTS / 'rev_states.csv').query("feature == 'spklzc_L5'").pivot(index='e', columns='state', values='v')
others32 = Y.drop("fc43390d").y_all_32
wup = U[["L5", "L6"]].dropna()

RS = json.loads((HERE / "replication" / "stats.json").read_text()); RP, RG, RL, RD = RS["primary"], RS["primary, sleep"], RS["primary, little sleep"], RS["discovery mice"]
RC = json.loads((HERE / "replication" / "controls.json").read_text()); FZ = json.loads((HERE / "replication" / "frozen_model.json").read_text())["coef"]["lzc12"]

REFS = {
 "casali": ("Casali et al.", 2013, r"Casali AG, Gosseries O, Rosanova M, Boly M, Sarasso S, Casali KR, et al. A theoretically based index of consciousness independent of sensory processing and behavior. \emph{Science Translational Medicine} 5(198)", "10.1126/scitranslmed.3006294"),
 "sch15": ("Schartner et al.", "2015", r"Schartner M, Seth A, Noirhomme Q, Boly M, Bruno MA, Laureys S, Barrett A. Complexity of multi-dimensional spontaneous EEG decreases during propofol induced general anaesthesia. \emph{PLOS ONE} 10(8):e0133532", "10.1371/journal.pone.0133532"),
 "schsleep": ("Schartner et al.", "2017a", r"Schartner MM, Pigorini A, Gibbs SA, Arnulfo G, Sarasso S, Barnett L, et al. Global and local complexity of intracranial EEG decreases during NREM sleep. \emph{Neuroscience of Consciousness}:niw022", "10.1093/nc/niw022"),
 "schpsy": ("Schartner et al.", "2017b", r"Schartner MM, Carhart-Harris RL, Barrett AB, Seth AK, Muthukumaraswamy SD. Increased spontaneous MEG signal diversity for psychoactive doses of ketamine, LSD and psilocybin. \emph{Scientific Reports} 7:46421", "10.1038/srep46421"),
 "ibl": ("International Brain Laboratory", 2025, r"International Brain Laboratory. A brain-wide map of neural activity during complex behaviour. \emph{Nature} 645:177--191", "10.1038/s41586-025-09235-0"),
 "harris": ("Harris and Thiele", 2011, r"Harris KD, Thiele A. Cortical state and attention. \emph{Nature Reviews Neuroscience} 12:509--523", "10.1038/nrn3084"),
 "yuzgec": ("Yüzgeç et al.", 2018, r"Yüzgeç Ö, Prsa M, Zimmermann R, Huber D. Pupil size coupling to cortical states protects the stability of deep sleep via parasympathetic modulation. \emph{Current Biology} 28:392--400", "10.1016/j.cub.2017.12.049"),
 "watson": ("Watson et al.", 2016, r"Watson BO, Levenstein D, Greene JP, Gelinas JN, Buzsáki G. Network homeostasis and state dynamics of neocortical sleep. \emph{Neuron} 90:839--852", "10.1016/j.neuron.2016.03.036"),
 "pigorini": ("Pigorini et al.", 2015, r"Pigorini A, Sarasso S, Proserpio P, Szymanski C, Arnulfo G, Casarotto S, et al. Bistability breaks-off deterministic responses to intracortical stimulation during non-REM sleep. \emph{NeuroImage} 112:105--113", "10.1016/j.neuroimage.2015.02.056"),
 "arena": ("Arena et al.", 2021, r"Arena A, Comolatti R, Thon S, Casali AG, Storm JF. General anesthesia disrupts complex cortical dynamics in response to intracranial electrical stimulation in rats. \emph{eNeuro} 8(4)", "10.1523/eneuro.0343-20.2021"),
 "dasilva": ("Dasilva et al.", 2020, r"Dasilva M, Camassa A, Navarro-Guzman A, Pazienti A, Perez-Mendez L, Zamora-López G, et al. Modulation of cortical slow oscillations and complexity across anesthesia levels. \emph{NeuroImage} 224:117415", "10.1016/j.neuroimage.2020.117415"),
 "gao": ("Gao et al.", 2017, r"Gao R, Peterson EJ, Voytek B. Inferring synaptic excitation/inhibition balance from field potentials. \emph{NeuroImage} 158:70--78", "10.1016/j.neuroimage.2017.06.078"),
 "colombo": ("Colombo et al.", 2019, r"Colombo MA, Napolitani M, Boly M, Gosseries O, Casarotto S, Rosanova M, et al. The spectral exponent of the resting EEG indexes the presence of consciousness during unresponsiveness induced by propofol, xenon, and ketamine. \emph{NeuroImage} 189:631--644", "10.1016/j.neuroimage.2019.01.024"),
 "lendner": ("Lendner et al.", 2020, r"Lendner JD, Helfrich RF, Mander BA, Romundstad L, Lin JJ, Walker MP, et al. An electrophysiological marker of arousal level in humans. \emph{eLife} 9:e55092", "10.7554/elife.55092"),
 "sv": ("Sanchez-Vives and McCormick", 2000, r"Sanchez-Vives MV, McCormick DA. Cellular and network mechanisms of rhythmic recurrent activity in neocortex. \emph{Nature Neuroscience} 3:1027--1034", "10.1038/79848"),
 "chauvette": ("Chauvette et al.", 2010, r"Chauvette S, Volgushev M, Timofeev I. Origin of active states in local neocortical networks during slow sleep oscillation. \emph{Cerebral Cortex} 20:2660--2674", "10.1093/cercor/bhq009"),
 "senzai": ("Senzai et al.", 2019, r"Senzai Y, Fernandez-Ruiz A, Buzsáki G. Layer-specific physiological features and interlaminar interactions in the primary visual cortex of the mouse. \emph{Neuron} 101:500--513", "10.1016/j.neuron.2018.12.009"),
 "niethard": ("Niethard et al.", 2016, r"Niethard N, Hasegawa M, Itokazu T, Oyanedel CN, Born J, Sato TR. Sleep-stage-specific regulation of cortical excitation and inhibition. \emph{Current Biology} 26:2739--2749", "10.1016/j.cub.2016.08.035"),
 "suzuki": ("Suzuki and Larkum", 2020, r"Suzuki M, Larkum ME. General anesthesia decouples cortical pyramidal neurons. \emph{Cell} 180:666--676", "10.1016/j.cell.2020.01.024"),
 "bharioke": ("Bharioke et al.", 2022, r"Bharioke A, Munz M, Brignall A, Kosche G, Eizinger MF, Ledergerber N, et al. General anesthesia globally synchronizes activity selectively in layer 5 cortical pyramidal neurons. \emph{Neuron} 110:2024--2040", "10.1016/j.neuron.2022.03.032"),
 "abasolo": ("Abásolo et al.", 2015, r"Abásolo D, Simons S, Morgado da Silva R, Tononi G, Vyazovskiy VV. Lempel-Ziv complexity of cortical activity during sleep and waking in rats. \emph{Journal of Neurophysiology} 113:2742--2752", "10.1152/jn.00575.2014"),
 "gonzlow": ("González et al.", 2022, r"González J, Mateos DM, Cavelli M, Mondino A, Pascovich C, Torterolo P, Rubido N. Low frequency oscillations drive EEG's complexity changes during wakefulness and sleep. \emph{Neuroscience} 494:1--11", "10.1016/j.neuroscience.2022.04.025"),
 "gonzspk": ("González et al.", 2023, r"González J, Cavelli M, Tort ABL, Torterolo P, Rubido N. Sleep disrupts complex spiking dynamics in the neocortex and hippocampus. \emph{PLOS ONE} 18(8):e0290146", "10.1371/journal.pone.0290146"),
 "jungmann": ("Jungmann et al.", 2024, r"Jungmann RM, Feliciano T, Aguiar LAA, Soares-Cunha C, Coimbra B, Rodrigues AJ, et al. State-dependent complexity of the local field potential in the primary visual cortex. \emph{Physical Review E} 110:014402", "10.1103/physreve.110.014402"),
 "fabus": ("Li et al.", 2022, r"Li D, Fabus MS, Sleigh JW. Brain complexities and anesthesia: their meaning and measurement. \emph{Anesthesiology} 137:290--302", "10.1097/aln.0000000000004293"),
 "medel": ("Medel et al.", 2023, r"Medel V, Irani M, Crossley N, Ossandón T, Boncompte G. Complexity and 1/f slope jointly reflect brain states. \emph{Scientific Reports} 13:21700", "10.1038/s41598-023-47316-0"),
 "montoya": ("Montoya et al.", 2026, r"Montoya P, Cifre I, Rosselló Sanz JL, Chialvo DR. EEG Lempel-Ziv complexity vis-à-vis autocorrelation function. \emph{arXiv} 2610.23231 (preprint)", "10.48550/arxiv.2610.23231"),
 "baranauskas": ("Baranauskas et al.", 2012, r"Baranauskas G, Maggiolini E, Vato A, Angotzi G, Bonfanti A, Zambra G, et al. Origins of 1/f$^2$ scaling in the power spectrum of intracortical local field potential. \emph{Journal of Neurophysiology} 107:984--994", "10.1152/jn.00470.2011"),
 "elboustani": ("El Boustani et al.", 2009, r"El Boustani S, Marre O, Béhuret S, Baudot P, Yger P, Bal T, et al. Network-state modulation of power-law frequency-scaling in visual cortical neurons. \emph{PLOS Computational Biology} 5(9):e1000519", "10.1371/journal.pcbi.1000519"),
 "helfrich": ("Helfrich et al.", 2026, r"Helfrich JD, Veit J, Helfrich RF. An inhibitory circuit motif governs oscillation-dependent coupling between aperiodic activity and neural spiking. \emph{bioRxiv} (preprint)", "10.64898/2026.04.16.719083"),
}


def table1():
    o = []
    for e, r in meta.sort_values("area").iterrows():
        g = lambda k, c="mouse": f2(float(Q[(Q.e == e) & (Q.model == k) & (Q.cv == c) & (Q.scope == "still") & (Q.target == "lzc12")].r2.iloc[0]))
        o.append(f"\\texttt{{{e}}} & {MOUSE[e].replace('_', chr(92) + '_')} & {r.area} & {r.n_ctx_units} & {r.n_L5_RS}/{r.n_L5_FS} & {Y.angle[e]:.0f} & {int(val.n_nrem[e])}/{int(val.n_rem[e])} & {g('cv_all')} & {g('spikes')} & {g('spikes', 'mouse+region')} \\\\")
    return "\n".join(o)


def table2():
    names = [("rate_all", "Mean firing rate (1)"), ("rates", "RS/FS rates (4)"), ("burst", "L5 bursts (2)"), ("coupling", "Coupling and spike-train LZC (3)"), ("nonsync", "All but synchrony (9)"), ("cv_all", "Population CV (1)"), ("cv_corr", "Population CV, shot noise removed (1)"), ("sync", "Synchrony: CV and OFF (4)"), ("spikes", "All spike features (13)"), ("spikes+csd", "Spikes (13) + laminar CSD coupling (2)"), ("labels", "State labels (2)"), ("labels+cv_all", "Labels (2) + population CV (1)"), ("labels+spikes", "Labels (2) + all spike features (13)")]
    return "\n".join(f"{n} & " + " & ".join(med(m(t, k)) for t in ("lzc12", "lzc4", "bip12", "slope", "pnorm")) + r" \\" + (r"\midrule" if k == "spikes+csd" else "") for k, n in names)


T = (HERE / "manuscript_template.tex").read_text()
T = re.sub(r"<<(.+?)>>", lambda k: str(eval(k.group(1))), T, flags=re.S)
cited = {k.strip() for c in re.findall(r"\\cite[pt]?(?:\[[^\]]*\])*\{([^}]+)\}", T) for k in c.split(",")}
assert cited == set(REFS), ("uncited/undefined", cited ^ set(REFS))
bib = "\n".join(f"\\bibitem[{a}({y})]{{{k}}} {t} ({str(y)}). \\href{{https://doi.org/{d}}}{{\\nolinkurl{{doi:{d}}}}}" for k, (a, y, t, d) in sorted(REFS.items(), key=lambda z: (z[1][0], str(z[1][1]))))
T = T.replace("%%BIB%%", bib)
out = HERE / "report" / "laminar_bridge_report.tex"; out.write_text(T)
r = subprocess.run([shutil.which("tectonic") or "tectonic", "-X", "compile", str(out)], capture_output=True, text=True)
print(r.returncode); print("\n".join(l for l in r.stderr.splitlines() if re.search("error|undefined|Overfull", l, re.I))[:2500])
