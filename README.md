<div align="center">

# Disentangling interference among ALP operators at the LHC with machine learning

**Three operators · six components · one allowed region**

[![Paper](https://img.shields.io/badge/paper-in%20preparation-orange)](#-citation)
[![Prior work](https://img.shields.io/badge/prior%20work-JHEP%2009%20(2024)%20101-blue)](https://arxiv.org/abs/2404.14833)
![Process](https://img.shields.io/badge/process-pp%20→%20t%20b̄%20j%20a%2C%20a%20→%20γγ-8A2BE2)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikitlearn&logoColor=white)
![MadGraph](https://img.shields.io/badge/MadGraph5__aMC-2.7.3-informational)

<img src="fig_schematic.jpg" alt="Schematic: three couplings, six components, one allowed region" width="95%">

<sub>**Fig. 1** · Acts I–II are schematic (curve shapes are illustrative, not results). Act III shows the fit results at m<sub>a</sub> = 50 GeV, f<sub>a</sub> = 3 TeV, 3000 fb<sup>−1</sup>, with the BDT gains for all three masses.</sub>

**[🎯 Idea](#-the-idea) · [📊 Results](#-results-at-a-glance) · [🧪 Simulation](#-simulation-setup) · [🗂️ Layout](#️-repository-layout) · [▶️ Run it](#️-run-it) · [❓ FAQ](#-faq) · [📚 Cite](#-citation)**

</div>

---

## 🎯 The idea

The ALP amplitude for `pp → t b̄ j a, a → γγ` is **linear** in three couplings, so the rate is a quadratic form:

$$|\mathcal{M}|^2=\sum_{k=1}^{6} c_k\,\sigma_k,\qquad c=\big(C_{a\phi}^2,\;C_{WW}^2,\;C_{GG}^2,\;C_{a\phi}C_{WW},\;C_{a\phi}C_{GG},\;C_{WW}C_{GG}\big)$$

Three *squares* and three *interference terms*. The goal is to **extract the six components σ<sub>k</sub> from only 15 simulated coupling points**, use them to predict any coupling point, and compute allowed regions in the (C<sub>aφ</sub>, C<sub>GG</sub>) plane. The question we ask is whether the interference among the three operators can be separated and measured at the HL-LHC.

```mermaid
flowchart LR
    A["15 simulated points<br/>C_GG ∈ {-1,0,1}<br/>C_aφ ∈ {-10,-3,0,3,10}"] --> B["Design matrix A<br/>(15 × 6)"]
    B --> C["Pseudo-inverse A⁺"]
    C --> D1["Histogram method<br/>bin-by-bin σ̂_k"]
    C --> D2["Classifier method<br/>event weights u_k"]
    D1 --> E["Closure test<br/>leave-one-point-out"]
    D2 --> E
    E --> F["Template fit<br/>25 bins ΔR(γγ) × pT(γγ)"]
    F --> G["Allowed regions<br/>in (C_aφ, C_GG)"]
    G --> L["Comparison with<br/>existing limits"]
    A --> H["Binary BDT<br/>signal vs background"]
    H --> I["BDT vs cut-and-count<br/>Asimov Z"]
```

<details>
<summary><b>🔍 Two ways to extract the components (click to expand)</b></summary>

| | **Histogram method** | **Classifier method** |
|---|---|---|
| Idea | Solve the 15 × 6 system **in every bin** | 15-class classifier → **per-event weights** u<sub>e,k</sub> |
| Formula | σ̂<sub>kb</sub> = Σ<sub>i</sub> A⁺<sub>ki</sub> H<sub>ib</sub> | u<sub>e,k</sub> = Σ<sub>i</sub> A⁺<sub>ki</sub> w̄<sub>i</sub> q<sub>i</sub>(x<sub>e</sub>) |
| Variables used | 1–2 at a time | all 18 at once |
| Noise | each bin carries its own MC noise | cross-fitting + bootstrap errors |
| Binning | enters the result | none enters the training |

</details>

---

## 📊 Results at a glance

<div align="center">
<img src="fig_main.jpg" alt="Allowed regions and existing limits on g_aγγ versus the benchmarks" width="85%">
</div>

<sub>**Fig. 2** · **(a)** 95 % C.L. allowed regions for m<sub>a</sub> = 50 GeV, f<sub>a</sub> = 3 TeV, 3000 fb<sup>−1</sup> (Asimov data). **(b)** Existing photon, gluon-fusion and top limits on g<sub>aγγ</sub> = 4/f<sub>a</sub> against the benchmarks, with the 95 % C.L. reach of the fit (m<sub>a</sub> = 25, 50, 100 GeV).</sub>


All numbers are for 3000 fb<sup>−1</sup> at √s = 14 TeV, Asimov data, C<sub>WW</sub> = C<sub>BB</sub> = 1, and f<sub>a</sub> = 10 TeV unless stated otherwise.

| | m<sub>a</sub> = 25 GeV | **m<sub>a</sub> = 50 GeV** | m<sub>a</sub> = 100 GeV |
|---|:---:|:---:|:---:|
| Closure test, mean χ²/ndf (histogram / classifier) | 1.02 / 1.32 | **1.00 / 1.21** | 1.58 / 2.49 |
| Classifier / histogram template error | 0.56 | **0.48** | 0.47 |
| BDT vs cuts, Asimov Z at all 15 points | +14 – 34 % | **+14 – 25 %** | +10 – 24 % |
| Shape information vs rate only (allowed area, tight cuts) | up to −8 % | **up to −34 %** | up to −55 % |

- **Interference is small.** Dropping the three interference terms changes the allowed area by about 3 % at most. It moves the best-fit point, but it does not fix the sign of C<sub>aφ</sub>: the mirror solutions ±C<sub>aφ</sub> stay allowed.
- **Histogram and classifier templates agree** in the allowed area to within −0.9 % / +5.5 % (50 GeV). The classifier closure is only approximate at 100 GeV.
- **BDT vs cuts:** the gain comes from a smaller background at an almost unchanged signal yield (see below).

<div align="center">
<img src="fig_bdt_vs_cuts.jpg" alt="Asimov significance of the BDT and of the cut-based selection at the 15 coupling points" width="60%">
</div>

### Comparison with existing limits (Fig. 2b)

The benchmarks use f<sub>a</sub> = 10 TeV as a reference value. They are compared with the existing limits on the photon, gluon and top couplings, written as g<sub>aγγ</sub> = 4/f<sub>a</sub> for C<sub>WW</sub> = C<sub>BB</sub> = 1:

| Limit | Source | How it is used |
|---|---|---|
| Photon | ATLAS light-by-light, Pb+Pb ([arXiv:2008.05355](https://arxiv.org/abs/2008.05355)) | g<sub>lim</sub> = 0.073, 0.110, 0.254 TeV<sup>−1</sup> at 25, 50, 100 GeV, applied to g<sub>aγγ</sub>√BR |
| Gluon | ATLAS [2211.04172](https://arxiv.org/abs/2211.04172), CMS [2405.18149](https://arxiv.org/abs/2405.18149), diphoton resonances | σ(gg→a)·BR·A with K = 2 and the Pythia acceptance, limits read from the figures: 5, 6, 30 fb |
| Top | Esser, Madigan, Sanz, Ubiali ([arXiv:2303.17634](https://arxiv.org/abs/2303.17634)), from ATLAS tt̄ p<sub>T</sub> | f<sub>a</sub> > 0.1695 \|C<sub>aφ</sub>\| TeV |

Smallest f<sub>a</sub> allowed by all limits (TeV):

| (C<sub>GG</sub>, C<sub>aφ</sub>) | 25 GeV | 50 GeV | 100 GeV |
|---|---:|---:|---:|
| (0, 10) | 21.6 | 23.2 | 13.5 |
| (0, 3) | 45.0 | 34.2 | 15.5 |
| (1, 10) | 720 | 827 | 972 |

The photon limit excludes the f<sub>a</sub> = 10 TeV benchmarks with C<sub>GG</sub> = 0 at all three masses. For C<sub>GG</sub> = 1 the gluon-fusion limit is much stronger than the photon limit. The fit still probes part of the (C<sub>GG</sub>, C<sub>aφ</sub>) plane that is not excluded only at m<sub>a</sub> = 100 GeV for C<sub>GG</sub> = 0; at 25 and 50 GeV it does not. The gluon limits use a proxy acceptance and values read from published figures, so they are estimates. The method itself is unaffected, since the signal scales as 1/f<sub>a</sub>².

---

## 🧪 Simulation setup

All samples: **pp collisions at √s = 14 TeV**, **L = 3000 fb⁻¹**, parton level in MadGraph, then Pythia 8 + Delphes 3.
Cross sections are quoted at **f<sub>a</sub> = 1 TeV**, event numbers are rescaled with (1 TeV / f<sub>a</sub>)².

<details open>
<summary><h3>🟢 Signal</h3></summary>

| Item | Setting |
|---|---|
| Process | `pp → t b̄ j a`, `t → b ℓ⁺ ν`, `a → γγ` (+ charge conjugate) |
| Generator | MadGraph5_aMC@NLO **2.7.3**, ALP EFT UFO model ([FeynRules ALPsEFT](https://feynrules.irmp.ucl.ac.be/wiki/ALPsEFT)) |
| Proton / jet | `p = j = g u c d s ū c̄ d̄ s̄` (4-flavour, no b) |
| ALP parameters | f<sub>a</sub> = 1 TeV, C<sub>WW</sub> = C<sub>BB</sub> = 1, ALP width computed automatically |
| ALP masses | **25, 50, 100 GeV** |
| Coupling grid | C<sub>GG</sub> ∈ {−1, 0, 1} × C<sub>aφ</sub> ∈ {−10, −3, 0, 3, 10} → **15 points** |
| Events | **5 × 10⁴ per point** at m<sub>a</sub> = 50 GeV; 2.5 × 10⁴ per point at 25 and 100 GeV |
| Generator cuts | p<sub>T</sub><sup>ℓ,b,j</sup> > 20 GeV, p<sub>T</sub><sup>γ</sup> > 15 GeV, \|η\| < 2.5; ΔR<sub>γγ</sub> > 0.2; ΔR > 0.3 for γb, γj, γℓ, bj, bℓ, jℓ (`cut_decays True`) |
| Shower / detector | Pythia 8 → Delphes 3, `delphes_card_ATLAS.dat`, anti-k<sub>t</sub> R = 0.4 (FastJet) |
| Largest / smallest σ (50 GeV) | 5.81 fb at (C<sub>GG</sub>, C<sub>aφ</sub>) = (0, 10) / 0.43 fb at (−1, 0) |

<details>
<summary>📄 <b>MadGraph script</b> (click to copy)</summary>

```text
import model ALP_int

define p = g u c d s u~ c~ d~ s~
define j = g u c d s u~ c~ d~ s~
define l+ = e+ mu+
define l- = e- mu-
define vl = ve vm
define vl~ = ve~ vm~

generate p p > t b~ j ax, (t > b l+ vl), ax > a a
add process p p > t~ b j ax, (t~ > b~ l- vl~), ax > a a

output tbja_ALP_det -f
launch tbja_ALP_det

shower=Pythia8
detector=Delphes
analysis=OFF
madspin=OFF
reweight=OFF

set param_card fa 1000
set param_card cwtil 1
set param_card cbtil 1
set param_card ma 50
set param_card decay 9000005 Auto
set param_card cgtil scan:[-1,0,1]
set param_card caphi scan:[-10,-3,0,3,10]

set run_card ebeam1 7000
set run_card ebeam2 7000
set run_card nevents 50000
set run_card iseed 45
set run_card use_syst False
set run_card cut_decays True

set run_card ptl 20
set run_card etal 2.5
set run_card ptb 20
set run_card etab 2.5
set run_card ptj 20
set run_card etaj 2.5
set run_card pta 15
set run_card etaa 2.5
set run_card draa 0.2
set run_card drab 0.3
set run_card draj 0.3
set run_card dral 0.3
set run_card drbj 0.3
set run_card drbl 0.3
set run_card drjl 0.3

/path/to/MG5_aMC_v2_7_3/Delphes/cards/delphes_card_ATLAS.dat
done
```

Run: `./bin/mg5_aMC simulation/tbja_delphes.mg5` (needs `install pythia8` and `install Delphes` once inside `mg5_aMC`). For the other masses change `set param_card ma` and the event number.

</details>
</details>

<details open>
<summary><h3>🔴 Backgrounds</h3></summary>

Four Standard-Model processes with a **genuine photon pair** and the same final state as the signal (no ALP):

| # | Process | σ (pb), 40 < m<sub>γγ</sub> < 60 GeV | Script |
|---|---|---:|---|
| 1 | `pp → t t̄ γγ`, **semileptonic** (one leptonic top) | 1.358 × 10⁻⁴ | `bg_ttaa.mg5` |
| 2 | `pp → t b j γγ` (+ c.c., `t → b ℓ ν`) | 6.232 × 10⁻⁵ | `bg_tbjaa.mg5` |
| 3 | `pp → W b b̄ j γγ` | 3.697 × 10⁻⁵ | `bg_wbbjaa.mg5` |
| 4 | `pp → t t̄ γγ`, **dileptonic** (two leptonic tops) | 2.890 × 10⁻⁵ | `bg_ttaa_dilep.mg5` |
| | **Sum** | **2.640 × 10⁻⁴ pb = 0.264 fb** | |

| Item | Setting |
|---|---|
| Events | 10⁵ per background at m<sub>a</sub> = 50 GeV; 5 × 10⁴ per background at 25 and 100 GeV |
| Diphoton mass | generated with 40 < m<sub>γγ</sub> < 60 GeV (50 GeV), 15 < m<sub>γγ</sub> < 35 GeV (25 GeV), 90 < m<sub>γγ</sub> < 110 GeV (100 GeV), so each ALP mass needs **its own background sample** |
| Model | Standard Model (`import model sm`), same proton/jet definitions as the signal |
| Shower / detector | Pythia 8 → Delphes 3 (ATLAS card), identical to the signal |
| Event weight | w = σ L / N<sub>gen</sub> (no f<sub>a</sub> factor) |

<details>
<summary>📄 <b>MadGraph script, background 1 (t t̄ γγ semileptonic)</b></summary>

```text
import model sm

define p = g u c d s u~ c~ d~ s~
define j = g u c d s u~ c~ d~ s~
define l+ = e+ mu+
define l- = e- mu-
define vl = ve vm
define vl~ = ve~ vm~

generate p p > t t~ a a, (t > b l+ vl), (t~ > b~ j j)
add process p p > t t~ a a, (t > b j j), (t~ > b~ l- vl~)

output BG_ttaa -f
launch BG_ttaa

shower=Pythia8
detector=Delphes
analysis=OFF
madspin=OFF
reweight=OFF

set run_card ebeam1 7000
set run_card ebeam2 7000
set run_card nevents 100000
set run_card iseed 45
set run_card use_syst False
set run_card cut_decays True
set run_card mmaa 40
set run_card mmaamax 60
# generator cuts as in the signal block above
```

The other three backgrounds use the same card; only the `generate`/`add process` lines change (see table).

</details>
</details>

<details>
<summary><h3>⚖️ Event weights</h3></summary>

For a signal sample at decay constant f<sub>a</sub>

$$w=\sigma\,L\,\Big(\frac{1\,\text{TeV}}{f_a}\Big)^2\frac{1}{N_\text{gen}},\qquad w_p=w\,\frac{\Gamma_a}{\Gamma(a\to\gamma\gamma)}$$

`w` gives expected event numbers (we use f<sub>a</sub> = 10 TeV unless stated otherwise). The **production weight** `w_p` removes the branching ratio of the individual run and is what the six-component extraction uses.

</details>

<details>
<summary><h3>🎚️ Object definition and event selection</h3></summary>

- \|η\| < 2.5 for photons, leptons and jets; p<sub>T</sub> > 20 GeV (photons), > 25 GeV (e, μ, jets)
- ≥ 2 photons, **exactly 1 lepton**, ≥ 2 jets, ≥ 1 b-tagged jet
- ALP candidate: two leading photons; mass window **\|m<sub>γγ</sub> − m<sub>a</sub>\| < 3 GeV** for the ML step and the template fit
- Cut-and-count reference (50 GeV): \|m<sub>γγ</sub> − 50\| < 2 GeV with ΔR<sub>γγ</sub> < 1 (and p<sub>T</sub><sup>γγ</sup> > 100 GeV in the BDT comparison); the window and cuts are mass-dependent
- 19 stored variables per event (photon p<sub>T</sub>/η, m<sub>γγ</sub>, p<sub>T</sub><sup>γγ</sup>, ΔR<sub>γγ</sub>, lepton/b/jet p<sub>T</sub>/η, m<sub>bℓ</sub>, ΔR<sub>bℓ</sub>, ΔR<sub>bj</sub>, ΔR<sub>ℓγ</sub><sup>min</sup>, E<sub>T</sub><sup>miss</sup>, H<sub>T</sub>); the multi-class classifier uses 18 of them (without m<sub>γγ</sub>)

</details>

---

## 🗂️ Repository layout

```text
.
├── simulation/              # MadGraph scripts: signal (tbja_delphes.mg5) and 4 backgrounds (bg_*.mg5)
├── notebooks/               # analysis notebooks (see run order below)
├── tables_new/              # bounds_curves_ma{25,50,100}.json written by the fit notebooks
├── plot_bounds_vs_ma.py     # makes Fig. 2b from the three JSON files
├── features_*/              # CSV features written by step 1
├── figures/                 # PDF figures written by the notebooks
└── README.md
```

---

## ▶️ Run it

**Setup**

```bash
git clone https://github.com/ouseph444/<repo-name>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy scikit-learn matplotlib joblib uproot awkward jupyter
```

**Notebook run order** (always run from the directory that contains `features_*/`)

- [ ] **0 · `xsec_total.ipynb`** → total cross sections of the 15 signal runs and the backgrounds (figure and LaTeX table)
- [ ] **1 · `analysis_pilot.ipynb`** → reads Delphes ROOT files, writes `features_*/sig_*.csv` (15), `BG_*.csv` (4), sample weights, cut-flow table, distribution figures
- [ ] **2 · `components_closure_15pts.ipynb`** → histogram method + leave-one-out closure test *(fast)*
- [ ] **3 · `ml_components_15pts.ipynb`** → classifier weights, cross-fitting, bootstrap errors *(slow)*; prints the mean classifier/histogram error ratio and writes `components_event_weights.csv`
- [ ] **4 · `fit_cg_ct_15pts.ipynb`** → allowed-region fit; copy the error ratio from step 3 into `ML_ERR_RATIO` by hand
- [ ] **4b · `Re_fit_cg_ct_15pts.ipynb`** → the same fit plus the comparison with the existing limits (cells 1b, 7 and 8); writes `tables_new/bounds_curves_ma<MA>.json`
- [ ] **any · `ml_bdt.ipynb`** → binary BDT vs cut-and-count (needs only step 1)
- [ ] **5 · `python plot_bounds_vs_ma.py tables_new`** → `figures_bounds/bounds_vs_ma.pdf` (needs the JSON files of all three masses)

```mermaid
flowchart LR
    S0["0 · xsec_total"]
    S1["1 · analysis_pilot"] --> S2["2 · components_closure"]
    S1 --> S3["3 · ml_components"]
    S1 --> S4["4 · fit_cg_ct"]
    S3 --> S4
    S3 --> S4b["4b · Re_fit_cg_ct"]
    S1 --> S4b
    S4b --> S6["5 · plot_bounds_vs_ma.py"]
    S1 --> S5["ml_bdt"]
```

For the other ALP masses use the `_ma25` and `_ma100` versions of the same notebooks.

> **Paths.** The notebooks were run on a workstation and contain absolute paths such as `FEAT_DIR = "/docker_workplace/ALP_3_EFT/50k/features_50k/"`. Set `FEAT_DIR` (and `ML_FILE`) at the top of each notebook to your own folders before running.

<details>
<summary><b>⚙️ Key settings</b></summary>

| Item | Value |
|---|---|
| Fit data | Asimov data, 25 bins in ΔR<sub>γγ</sub> × p<sub>T</sub><sup>γγ</sup>, 20 % background normalisation nuisance |
| Region | χ² < 5.99 (95 % C.L., two parameters); scan C<sub>aφ</sub> ∈ [−12, 12], C<sub>GG</sub> ∈ [−1.6, 1.6] |
| Luminosity | 3000 fb⁻¹ |
| Fixed couplings | C<sub>WW</sub> = C<sub>BB</sub> = 1 |
| Multi-class classifier | `HistGradientBoostingClassifier`, 15 classes, 18 inputs, 100 iterations, learning rate 0.1, max 15 leaves, ≥ 40 events per leaf, L2 = 1; 3-fold cross-fitting |
| Errors | bootstrap, 20 resamples (6 components); 3 resamples per held-out point in the closure test |
| Template error in the fit | classifier template error = histogram error × `ML_ERR_RATIO` (0.48 at 50 GeV; 0.60 and 0.75 at 25 and 100 GeV, from the closure ratio times √(χ²/ndf)) |
| Binary BDT | `HistGradientBoostingClassifier`, ≤ 500 iterations, learning rate 0.05, depth 5, early stopping; threshold from Asimov Z at (C<sub>GG</sub>, C<sub>aφ</sub>) = (0, 10) |
| Existing limits | cell 1b of `Re_fit_cg_ct_15pts*.ipynb`: `BOUND_INPUTS` (gluon limits 5, 6, 30 fb; K = 2; photon g<sub>lim</sub>), `TOP_BOUND_GEV = 169.5` |

</details>

---

## ❓ FAQ

<details><summary><b>Why can 15 points determine six components?</b></summary>
The rate is quadratic in three couplings, hence exactly six independent terms. Fifteen points over-determine the 15 × 6 system, which is solved by least squares with the pseudo-inverse A⁺ = (AᵀA)⁻¹Aᵀ. The leave-one-out closure test checks it without extra simulation.
</details>

<details><summary><b>Why is the sign of C<sub>aφ</sub> not determined?</b></summary>
A model with only the squares depends on C<sub>aφ</sub><sup>2</sup> and C<sub>GG</sub><sup>2</sup>. The interference terms carry the sign information, but they are small, so the mirror solutions remain at the present precision. The full model is not exactly symmetric, but the difference is too small to remove them.
</details>

<details><summary><b>Why are the benchmarks rescaled in the paper?</b></summary>
For C<sub>GG</sub> = 0 the photon limit from light-by-light scattering excludes f<sub>a</sub> = 10 TeV at all three masses, so the benchmarks are rescaled to the smallest f<sub>a</sub> allowed by all limits (table above). The signal scales as 1/f<sub>a</sub>², so the extraction of the components is unchanged.
</details>

<details><summary><b>Can I use another ALP mass?</b></summary>
Yes, but the signal needs its own 15 points <i>and</i> a new background sample generated in the matching m<sub>γγ</sub> window (see the background table).
</details>

<details><summary><b>Which assumptions limit the result?</b></summary>
Only irreducible backgrounds (no fake photons), a 20 % background normalisation systematic, Asimov data without pseudo-experiments, fixed C<sub>WW</sub> = C<sub>BB</sub> = 1 and fixed f<sub>a</sub>, Delphes detector simulation, and an ad-hoc error factor for the classifier templates. The gluon-fusion limits use a Pythia acceptance proxy and values read from published figures.
</details>

---

## 📚 Citation

Prior work this analysis extends:

```bibtex
@article{Cheung:2024wve,
  author  = {Cheung, Kingman and Lu, Chih-Ting and Ouseph, C. J. and Sarmah, Priyanka},
  title   = {Exploring interference effects between two ALP effective operators at the LHC},
  journal = {JHEP},
  volume  = {09},
  pages   = {101},
  year    = {2024},
  eprint  = {2404.14833},
  archivePrefix = {arXiv}
}

@article{Cheung:2026fus,
    author = "Cheung, Kingman and Ouseph, C. J.",
    title = "{Disentangling interference among ALP operators at the LHC with machine learning}",
    eprint = "2612.29834",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "12",
    year = "2026"
}
```

This work: K. Cheung and C.J. Ouseph, *Disentangling interference among ALP operators at the LHC with machine learning*, in preparation.

## ✉️ Contact

Dr. C.J. Ouseph (Melbin) · GitHub [@ouseph444](https://github.com/ouseph444) · [ouseph444.github.io](https://ouseph444.github.io)
