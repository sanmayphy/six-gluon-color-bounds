# Exact bounds on the full-color to leading-color ratio of squared six-gluon MHV tree amplitudes

Sanmay Ganguly, Department of Physics, Indian Institute of Technology Kanpur, Uttar Pradesh 208016, India (ORCID [0000-0003-1285-9261](https://orcid.org/0000-0003-1285-9261))

This repository holds the code and the verification scripts of the paper [arXiv:2612.11942](https://arxiv.org/abs/2612.11942), the instructions for repeating its
checks, and an overview of how its proofs are built. The archived version, with the two event samples of the paper, is the
Zenodo record [doi:10.5281/zenodo.24904481](https://doi.org/10.5281/zenodo.24904481). Version 1.0 of the record was made for version 1 of the preprint. The files here follow the
revised paper; the section [Changes since version 1.0 of the record](#changes-since-version-10-of-the-record) lists the main differences.

## The result

Leading-color event generation reweights events to full color with the ratio *r* of the full-color to the leading-color
squared amplitude. For *n* gluons in SU(*N*) gauge theory the leading-color approximation gives *r* = 1 − 1/*N*². The paper
asks which values *r* can take. For tree-level MHV amplitudes of any multiplicity and every *N*, the approximation is exact
for the color sum taken without complex conjugation, and for the physical color sum whenever all but one of the gluon
directions lie on one circle of the celestial sphere, which for real momenta means planar events. Six gluons are the first
multiplicity at which the subleading-color term is not fixed, and there MHV amplitudes obey

<p align="center">1 − 1/<i>N</i>² ≤ <i>r</i><sub>MHV</sub> ≤ (1 − 1/<i>N</i>²)(1 + 3/(2<i>N</i>²)), that is 8/9 ≤ <i>r</i><sub>MHV</sub> ≤ 28/27 for SU(3).</p>

The floor is reached only by planar events, and the ceiling only when the six gluons move along the coordinate axes of some
Lorentz frame. For other helicities the Kleiss-Kuijf relations confine *r* between exact rational eigenvalues of the color
matrix.

## How the proofs are built

Every result of the paper is a statement about one number per event, the ratio *r*: the color matrix evaluated on the
vector of color-ordered amplitudes and divided by its leading-color value. The proofs never need the value of *r* at a
particular event. They rewrite this quotient exactly, step by step, until what is left is either an identity that holds
for every number of gluons or a finite computation. Figure 1 shows which result uses which, and Figure 2 shows the
construction behind it. Equation numbers are those of the paper. The parts named in the boxes are those of the author's
step-by-step derivations, a separate document; the checks of Part *n* are in `proof_check/checks/check_nn_*.py`, so that,
for example, those of Part 10, the sum of squares of the floor, are in `check_10_sos.py`.

<p align="center"><a href="figures/flowmap.pdf"><img src="figures/flowmap.svg" alt="Flow map of the proofs" width="100%"></a></p>

**Figure 1. Flow map of the proofs.** Each box is a result of the paper, or a group of equations proved together, with
its equation numbers and the parts of the derivations that derive it. The color of a box gives the status of its
derivation: derived by hand (D), by hand together with one exact finite computation (D+C), computer-assisted (C),
numerical evidence (N) or input (I). An arrow points from a result to a result whose proof uses it; arrows implied by a
chain of others are omitted, and the inputs in the top box are used throughout. The boxes in the bottom band are used by
none of the proofs above them, and each names the equations it rests on. Click the figure for a PDF.

The proofs run along three strands. On the left is geometry: the celestial dictionary, Eq. (5), turns linear
dependence of momenta into concyclicity of their directions and leads to the parity-odd invariants and their Gale duality,
Eq. (43). In the middle is color algebra: the color matrix is organized by the genus of the surface into which
two color traces glue, Eq. (9), and U(1) decoupling turns this genus expansion into the partial-sum formula,
Eq. (11). On the right are the MHV identities: the Parke-Taylor vector and the color operators give the
dressed eikonal insertion, Eq. (28), which drives the inductions behind the holomorphic color sum,
Eq. (29), and the pairing identity, Eq. (37). These fix *r*<sub>MHV</sub> = 1 − 1/*N*² on
planar events and on the whole equality locus. The strands meet at six points. The partial-sum formula, the Kleiss-Kuijf
relations and the representations of the Kleiss-Kuijf subspace give the Mangano-Parke form, Eq. (41), the
parity-odd invariants turn it into a sum of squares, Eq. (48), and together with the equality locus this proves
the floor, Eq. (50). The same reduction with a larger certificate, Eq. (54), gives the
ceiling and the band, Eq. (52).

<p align="center"><a href="figures/design.pdf"><img src="figures/design.svg" alt="The construction of the proofs as a chain of reductions" width="100%"></a></p>

**Figure 2. The construction of the proofs as a chain of reductions.** The top box is the quantity that every result of
the paper concerns. The left column follows the color side to the six-point bounds, which end in an exact finite
computation; the right column follows the kinematic side to identities for every number of gluons. The columns meet where
the partial sums are evaluated on the Parke-Taylor vector, and again in the equality cases. Each arrow names the tool of
its step and the parts of the derivations that carry it out. Click the figure for a PDF.

On the color side, the Fierz identity turns every entry of the color matrix into a power of *N*, one factor for each
closed color loop. The genus expansion and U(1) decoupling then write *r* through partial sums Γ<sub>k</sub> weighted by
powers of 1/*N*². This formula holds for every helicity and every *N*, and it gives a floor whenever the
partial sums are non-negative; at six points only Γ<sub>1</sub> is left. On the kinematic side, all
color orderings of an MHV amplitude share one prefactor, which cancels in *r*, and what remains is the Parke-Taylor vector
of the celestial coordinates of the gluons. Lorentz transformations act on these coordinates as Möbius maps, so
*r*<sub>MHV</sub> is a Möbius-invariant function of *n* points on the celestial sphere.

Complex conjugation comes last. The color-summed square pairs the Parke-Taylor vector with its complex conjugate, which is
not holomorphic, so the proofs establish their identities for the bilinear form in which both vectors are rational
functions of the celestial coordinates, and restore conjugation only at the end. The holomorphic color sum and the pairing
identity follow from one induction on the number of gluons. By the eikonal insertion, the difference of the two sides is a
rational function of the celestial coordinate of one gluon that vanishes at infinity; its double poles cancel by the color
algebra (the adjoint Casimir *C*<sub>A</sub> = 2*N*) and its simple poles by Bose symmetry, so it vanishes. When all the
gluon directions lie on one circle, or all but one, conjugation does nothing or changes a single entry, and
*r*<sub>MHV</sub> = 1 − 1/*N*².

At six points the Mangano-Parke form reduces both bounds to one interference term, and each bound becomes the
non-negativity of a polynomial in the twelve real coordinates of six points. A sum-of-squares certificate is found
numerically, by semidefinite programming, which is not part of any proof; only the final identity is proved. Complexified,
and reduced by Möbius covariance to a slice on which a polynomial of degree at most four in each of six variables vanishes
once it vanishes on a 5<sup>6</sup> grid, it is proved by 15 625 exact evaluations. For the ceiling, whose rational Gram
matrices have a common denominator of about 10<sup>82</sup>, the evaluations are made modulo 15 primes and combined by the
Chinese remainder theorem, and the positivity of its thirteen Gram blocks is an exact factorization over the rationals.
When a bound is attained, every square of its certificate vanishes. For the floor this forces five gluon directions onto
one circle, which for physical events means a planar event. For the ceiling an ideal-membership computation leaves at most
30 points in a fixed chart, and the 30 Möbius classes of labeled octahedra are such points.

Every computer-assisted step is thus a finite object (a table of 5<sup>6</sup> values, thirteen Gram matrices, or lists of
polynomials with their quotients) whose verification needs only exact arithmetic, and each is verified by code that does
not rely on the software that found it. Numerical evidence never enters a proof; it sits in the bottom band of Figure 1.

## Repeating the checks

From a clone of this repository:

```console
git clone https://github.com/sanmayphy/six-gluon-color-bounds.git
cd six-gluon-color-bounds
python -m pip install -r requirements.txt
python proof_check/checks/run_all.py
```

`run_all.py` runs every check script, prints one line per script and a total, and exits with status 0 when all checks pass.
With Julia available, all 387 checks pass (tested with Python 3.13.11). Check C15.10 needs Julia with the packages of `proof_check/checks/julia`
(`julia --project=proof_check/checks/julia -e 'using Pkg; Pkg.instantiate()'`); without them it reports SKIP and is not
counted. Run everything from the top folder of the repository; the scripts in `amplab/` and `crosscheck/` run as modules,
for example `python -m crosscheck.degree_two_pairing`.

### What checks what

| Result of the paper | Script (check tags) |
|---|---|
| Eq. (48), sum-of-squares certificate of the color floor | `proof_check/checks/check_10_sos.py` (C10.2); `python -m crosscheck.xh_certificate --exact`; an independent symbolic proof, `python -m crosscheck.xh_certificate_symbolic` (about 25 min) |
| Eq. (52), the band 1 − 1/N² ≤ r ≤ (1 − 1/N²)(1 + 3/(2N²)) | `check_11_floor.py` (C11.1), `check_15_ceiling.py` (C15.5) |
| Eq. (54), ceiling certificate: seeds and Gram matrices | `check_15_ceiling.py` (C15.3, C15.5), which reads `proof_check/checks/data/ceiling_certificate.json` |
| equality case of the ceiling: polynomial lists | `check_15_ceiling.py`, which reads `proof_check/checks/data/ceiling_equality_basis.json`; C15.10 with `proof_check/checks/julia/ceiling_equality.jl` |
| Eq. (62), the tilted-axis family | `check_16_structure.py` (C16.11) |
| Eq. (G1), the degree-two pairing identity | `check_12_beyond.py`; `python -m crosscheck.degree_two_pairing` (about 20 s) |
| the other equations and statements, as printed | `proof_check/checks/check_00_conventions.py` to `check_16_structure.py` |
| Table I and the BCJ floor of Sec. III | `python -m crosscheck.kk_spectra_exact`, `crosscheck.bcj_floor_search`, `crosscheck.bcj_floor_channels` |
| Sec. VII, the failure of partial-sum positivity at ten points | `check_12_beyond.py` (C12.17); `python -m crosscheck.ten_gluon_partial_sums` (about 2 min, 1 GB of memory) |
| Secs. III C and VIII, seven-gluon NMHV amplitudes below the sampled range | `check_12_beyond.py` (C12.18) |
| equality locus on physical kinematics (Sec. V) | `python -m crosscheck.physical_locus`, `crosscheck.certificate_momentum_form` |
| App. A, the generator | `python -m amplab.run_checks`, `crosscheck.bhpz_conventions`, `crosscheck.validate_fastgen`, `crosscheck.limit_checks`; the MG5_aMC comparison with `crosscheck/run_mg5.py` (see `mg5/README.md`) |
| App. B, analytic properties of the amplitudes (Table III) | `python -m crosscheck.mhv_properties`, `crosscheck.nmhv_properties` |
| every number of the paper, `paper_results.json` | `check_17_results.py` (C17.1-C17.5); rebuild with `python -m crosscheck.paper_results` (needs the samples in place) |
| App. A samples and the acceptance rates of Sec. VI F | `crosscheck/make_dataset.py`, `crosscheck/make_lhc_dataset.py`, `crosscheck/sample_acceptance.py`; `check_13_applications.py` (C13.9) |

The archived outputs of these scripts are in `crosscheck/data/` (JSON files, and `fastgen_vs_bg.npz` and
`mg5_compare.npz` for the comparisons of App. A). Most checks read the LaTeX source of the paper in
`docs/paper/theory_prd_paper/` and test its formulas and numbers as printed.

## The event samples

The two event samples of App. A of the paper are too large for this repository; they are on Zenodo. To use them with the code, download them into the top folder of the repository, check them against the record's checksums and move them to the paths the scripts expect:

```console
for f in fixed_energy_sample.npz lhc_like_sample.npz lhc_like_sample_meta.json SHA256SUMS; do
  curl -L -o "$f" "https://zenodo.org/records/24904482/files/$f?download=1"
done
shasum -a 256 --ignore-missing -c SHA256SUMS
mkdir -p crosscheck/data/lhc
mv fixed_energy_sample.npz crosscheck/data/events.npz
mv lhc_like_sample.npz crosscheck/data/lhc/lhc_events.npz
mv lhc_like_sample_meta.json crosscheck/data/lhc/lhc_meta.json
python -m crosscheck.sample_acceptance    # rewrites crosscheck/data/sample_acceptance.json from the samples
```

Both samples are NumPy archives (`numpy.load`). The conventions are those of Badger, Henn, Plefka and Zoia
(arXiv:2306.05976): all momenta are outgoing, so the two beams (legs 1 and 2) have negative energy; momenta are in GeV as
(E, p_x, p_y, p_z); the gauge group is SU(3) and the couplings are stripped. A helicity is an index h = 0, …, 63: leg L = 1,
…, 6 has helicity + when bit 6 − L of h is set (bit 0 is the least significant), in the all-outgoing convention.

**Fixed-energy sample** (`fixed_energy_sample.npz`, 300 000 events): flat phase space at √s = 1 TeV with p_T > 20 GeV and
|s_ij| > 10³ GeV² among the outgoing gluons; each event carries one helicity, drawn in proportion to its leading-color weight.

| Array | Shape | Content |
|---|---|---|
| `mom` | (300000, 6, 4) | momenta |
| `hsel` | (300000,) | drawn helicity |
| `fc_sel` | (300000,) | full-color squared amplitude \|M_FC\|² at the drawn helicity |
| `lcp_sel` | (300000,) | leading-color squared amplitude \|M_LC\|² = N⁶ Σ_σ \|A_σ\|² (Eq. (4)) at the drawn helicity |
| `lcd_sel` | (300000,) | color-diagonal sum `c11` Σ_σ \|A_σ\|² at the drawn helicity |
| `fc_sum`, `lcp_sum` | (300000,) | `fc` and `lcp` summed over the 64 helicities |
| `fc_full`, `lcp_full`, `lcd_full` | (20000, 64) | all 64 helicities for the first 20 000 events |
| `c11` | () | diagonal element of the SU(3) color matrix used for `lcd` |

**LHC-like sample** (`lhc_like_sample.npz`, 10⁶ events): pp collisions at √S = 14 TeV with the gg luminosity of NNPDF2.3
NLO at μ_F = m_Z; the outgoing gluons satisfy p_T > 30 GeV, |η| < 6 and ΔR > 0.4. The events are unweighted against the
helicity-summed leading-color weight of the single flow σ = (1 2 3 4 5 6), with the beams as legs 1 and 2, and each event
carries one helicity, drawn in proportion to its leading-color weight.

| Array | Shape | Content |
|---|---|---|
| `mom` | (1000000, 6, 4) | momenta |
| `hsel` | (1000000,) | drawn helicity |
| `fc_sel`, `lcp_sel` | (1000000,) | as in the fixed-energy sample |
| `x1`, `x2` | (1000000,) | momentum fractions of the two beams |
| `grid` | (9, 201) | bin edges of the adaptive phase-space grid |

`lhc_like_sample_meta.json` lists the setup, the maxima of the two unweighting stages, the efficiencies, the overweight
counts, the range of r and the run time. In both samples the ratio of the paper is r = `fc_sel` / `lcp_sel`.

The samples can be regenerated: `python -m crosscheck.make_dataset --n 300000 --workers 8` (fixed seeds, a few minutes)
and, after downloading the PDF grid with
`curl -sSL https://lhapdfsets.web.cern.ch/current/NNPDF23_nlo_as_0118.tar.gz | tar xz -C crosscheck/data/pdf`,
`python -m crosscheck.make_lhc_dataset --n 1000000 --workers 8` (about 10 h on 8 cores). Both scripts also write copies in
the training format of FASTColor (arXiv:2509.07068), which are not part of the Zenodo record.

## Requirements

Python 3.11 or later with NumPy, SciPy, SymPy and mpmath (`requirements.txt` gives the tested versions). Optional:
Matplotlib and mplhep for `crosscheck/equality_locus_figure.py`; Julia 1.10 with Groebner.jl for check C15.10; MG5_aMC
3.5.6 and gfortran for the comparison of App. A (`mg5/README.md`).

## Repository layout

| Folder | Contents |
|---|---|
| `amplab/` | exact amplitudes: spinor helicity, Berends-Giele recursion, color matrices, the scattering-equation solver and the Roiban-Spradlin-Volovich form for NMHV (`chy.py`), the six-gluon generator (`fastgen.py`) and its checks (`run_checks.py`) |
| `crosscheck/` | the scripts behind the paper's numbers and proofs, with their archived outputs in `crosscheck/data/` |
| `trackb/` | two helper modules and the color matrix used by the sample scripts |
| `proof_check/checks/` | the verification suite (`run_all.py`), the certificate data (`data/`) and the Julia check of the equality case (`julia/`) |
| `docs/paper/theory_prd_paper/` | LaTeX source and figures of the paper (the arXiv preprint, included for the checks) |
| `mg5/` | card, drivers, patch and build scripts for the MG5_aMC comparison |
| `figures/` | Figures 1 and 2 of this README, as SVG and PDF |

`MANIFEST.sha256` lists the SHA-256 checksums of all other files of the repository. To compare them, run

```console
shasum -a 256 -c MANIFEST.sha256
```

## Changes since version 1.0 of the record

Version 1.0 of the Zenodo record holds the text of version 1 of the preprint. The text here is the revised one, prepared
as version 2:

- **Sec. VII.** The paper now conjectures the floor *r*<sub>MHV</sub> ≥ 1 − 1/*N*² itself for every number of gluons. Version 1
  conjectured more, that every partial genus sum Γ<sub>k</sub> is non-negative. This fails at ten points, close to planar
  events, while *r*<sub>MHV</sub> stays above the floor there. Secs. I, II and VIII follow.
- **Secs. III C and VIII.** Seven-gluon NMHV amplitudes go much lower than the sampled *r* ≈ 0.844 when one minimizes over the
  kinematics. The remark in version 1 on what sets their lower bound is withdrawn.
- **Checks.** C12.17 and C12.18 in `proof_check/checks/check_12_beyond.py` are new and test these statements.
  `crosscheck/ten_gluon_partial_sums.py`, also new, evaluates the partial genus sums in exact arithmetic at two explicit 2 → 8
  events.

The bounds at six gluons, the numbered equations, the other scripts and the event samples are the same.

## Licenses

Code: MIT License (`LICENSE`). Event samples, `paper_results.json`, certificate data, archived outputs and the documentation:
CC BY 4.0 (`LICENSE-DATA.md`). The LaTeX source of the paper is its arXiv preprint, included only so that the checks can read
it; it is not covered by CC BY, and copyright remains with the author.

## How to cite

Please cite the paper ([arXiv:2612.11942](https://arxiv.org/abs/2612.11942)) and the Zenodo record ([doi:10.5281/zenodo.24904481](https://doi.org/10.5281/zenodo.24904481)). `CITATION.cff` has both, and the **Cite this
repository** button of GitHub reads it.
