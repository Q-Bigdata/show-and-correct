# Show and Correct

How should a platform display earlier judgments and combine the answers it receives? This code compares seven display designs and several ways to correct a posted mean. It measures how closely each approach recovers the crowd's pre-exposure mean and how accurately it predicts the true value.

## Run from the repository root

The reference run used Python 3.13.5 on Windows, the versions in `requirements.txt` and one thread per numerical library. Supply the six original files listed below in a local folder named `sources`. Do not extract the four ZIP files.

```sh
python -m pip install -r requirements.txt
python verify.py --sources sources
python code/run_all.py --data data --out output
python verify.py --output output
```

The input check verifies SHA-256 hashes before placing files in the expected subdirectories. Use an empty output directory for each run. The default seed is 20261226. The main analyses use 2,000 bootstrap draws, the second-attempt contrast uses 5,000, and the main replay uses 100 arrival orders per crowd with two rotations. The optional `--quick` simulation uses fewer draws and does not reproduce the reference estimates.

The percentage of loss removed is meaningful only for positive baseline excess. The main replay table omits this percentage when excess loss under Show is below 0.02.

The output check compares 44 reference values and checks for 18 TeX files and seven plots. The design comparison is in `output/seq_T4.csv` and `output/seq_T4acc.csv`. Files named `fig7_field_test.png` and `fig6_sequential_designs.png` appear as Figures 6 and 7 respectively. The other generated figures are 2–5 and EC.1. Figure 1 is a separate TikZ schematic. Build it with a TeX installation providing standalone, mathptmx and TikZ.

```sh
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output diagram/fig1_schematic.tex
```

Alternatively, use Tectonic with its required packages available locally.

~~~sh
tectonic --only-cached --outdir output diagram/fig1_schematic.tex
~~~

## Replaying the display designs

Keep the original ordering of each target crowd in the harmonized data. Within each eligible donor crowd, target crowd and validation crowd, rank the absolute error from smallest to largest. Assign tied values their average one-based rank and divide by the number ranked. The first band includes 1/3. The second band includes 2/3.

The signed gap determines the order of donors. Equal gap keys retain ascending order of network, group number, task and subject identifier. A query exactly on the boundary between two 25-neighbour windows uses the left window. A fixed uniform draw then names the same position in that window. These rules also apply to the gap in the additive model. The accuracy ranking is only used for the accuracy-matched model.

Run the four regression tests with `python tests/test_replay.py`. They cover tied ranks, group cutoffs, an exact midpoint, reordered records and duplicated identifiers. Monte Carlo draws use seed 20261226 with deterministic offsets. Replay intervals resample target groups and condition on simulated paths, donor pools and calibration fits. Percentage intervals use draws with positive excess loss under Show. If no such draws exist, both bounds are null.

## Data sources and availability

We use harmonized observations from [Becker et al. (2017)](https://doi.org/10.1073/pnas.1615978114) and [Lorenz et al. (2011)](https://doi.org/10.1073/pnas.1008636108) distributed by [Almaatouq et al. (2022)](https://doi.org/10.1038/s41598-022-20551-7). Download `becker2017.csv` and `lorenz2011.csv` from the [pinned source tree](https://github.com/amaatouq/task-dependence/tree/e35045823a56a120ad87adf580d38ad76a521e28/data/prior_research_data).

We use the [Simoiu et al. (2019)](https://doi.org/10.1609/hcomp.v7i1.5271) experiment. Download `answers.csv.zip`, `tasks.csv.zip`, `domains.csv.zip` and `users.csv.zip` from the [pinned source tree](https://github.com/stanford-policylab/wisdom-of-crowds/tree/7493738b56016d302d332efa672c6f5a0ccd0cef/data/original). File hashes are in `verify.py`.

Third-party data are not redistributed in this repository. Consult each source for its terms. Derived summaries, simulated trajectories and plots are regenerated locally. The replication package contains the derived results for review. Shareable derived outputs are intended for a separate data archive after acceptance.

## Interpretation

The network and laboratory studies observe first answers. The sequential study uses a separate control arm as a benchmark. A match counts a response within numerical tolerance of the display. The network analysis uses the supplied question-level scale. Network and laboratory bootstrap intervals hold isotonic predictions fixed.

## License

The original code is distributed under the [MIT License](LICENSE). Source data and third-party software retain their own terms.
