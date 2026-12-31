"""Check local source files or selected numerical results."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path

INPUTS = {
    "becker2017.csv": "2c12eac9df56e80bd8d4145b574116a54910e2efa888cf48a190ec1746c16fa1",
    "lorenz2011.csv": "76158c03002be8a8f2fcc3ff9a40632c6ee6fef04e1bde1666cdfa5b917acd13",
    "answers.csv.zip": "d875a1b2d7d1d49d117379654869d2136d6179672bb9ba9bb19ae4f466ddb79b",
    "tasks.csv.zip": "c06cdc2197ff45a35caa5dfbcaccaffaaf3c82eeb107b66882d2da58041480f9",
    "users.csv.zip": "ebb2b86e1467e55a4b4dcf7285537e3e3ef0fbe0bd33d6532ec6499a8ed6f22a",
    "domains.csv.zip": "bd5d481d1efa6d0ed217a27ca205f8f7985491f6d73318a485a42e4b3f3c0a8a"
}
EXPECT = {
    "becker_rows": 4275,
    "becker_crowds": 117,
    "alpha_crowd_all": 0.628484874575,
    "rf_pooled_alpha_ind": 0.551594122297,
    "cen_SCC_rec": 0.199107477942,
    "cen_SCR_rec": 0.19495253264,
    "cen_SHOW_rec": 0.344193395907,
    "dec_SCC_rec": 0.170351581204,
    "learn_did_net": -0.049465636375,
    "woc_cons_tasks": 379,
    "woc_cons_domains": 19,
    "woc_cons_copy_share": 0.327320052057,
    "woc_cons_SCR_removed": 0.057449699614,
    "woc_cons_SCR_removed_lo": -0.252119833963,
    "woc_cons_SCR_removed_hi": 0.289360681172,
    "woc_cons_SCB_removed": 0.080440277511,
    "woc_cons_aI_all": 0.33143150828,
    "seq_tasks": 152,
    "seq_R": 100,
    "seq_first1_removed_SCC": 0.866734376936,
    "seq_runmean_removed_SCC": 0.682591022281,
    "r3_cen_match": 0.107171242345,
    "theory_max_abs_dev": 0.005535694923,
    "lz_aggregated_SCC_bias": -0.663660063007,
    "lz_aggregated_SCR_bias": -0.542861324181,
    "lz_aggregated_d_SCC_SHOW_mse": 0.440752474445,
    "seq_runmean_excess_SHOW": 0.023364658152,
    "seq_runmean_excess_SCC": 0.007416152259,
    "seq_first1_excess_SHOW": 0.15808248915,
    "seq_first1_excess_SCC": 0.021066961412,
    "seqacc_last1_excess_SHOW": -0.036509980218,
    "seqacc_last1_excess_SCC": -0.037327877396,
    "seqacc_last3_excess_SHOW": -0.035452723779,
    "seqacc_last3_excess_SCC": -0.037636684171,
    "seqacc_runmean_excess_SHOW": -0.01826844551,
    "seqacc_runmean_excess_SCC": -0.037344346643,
    "seqacc_rand3_excess_SHOW": -0.016310066386,
    "seqacc_rand3_excess_SCC": -0.035980766716,
    "seqacc_first5_excess_SHOW": 0.020345534937,
    "seqacc_first5_excess_SCC": -0.032257211457,
    "seqacc_first3_excess_SHOW": 0.04322061051,
    "seqacc_first3_excess_SCC": -0.032008223132,
    "seqacc_first1_excess_SHOW": 0.118688343823,
    "seqacc_first1_excess_SCC": -0.026138570895
}
FIGURES = [
    "fig2_theory_mse.png",
    "fig3_response_function.png",
    "fig4_becker_recovery.png",
    "fig5_lorenz_bias.png",
    "fig6_sequential_designs.png",
    "fig7_field_test.png",
    "figEC1_learning_curve.png"
]
TABLES = [
    "numbers.tex",
    "tab1_response.tex",
    "tab2_becker.tex",
    "tab3_lorenz.tex",
    "tab4_sequential.tex",
    "tab5_field.tex",
    "tabEC_distance.tex",
    "tabEC_field_arms.tex",
    "tabEC_hscale.tex",
    "tabEC_individual.tex",
    "tabEC_inference.tex",
    "tabEC_lorenz_proxies.tex",
    "tabEC_montecarlo.tex",
    "tabEC_postfed.tex",
    "tabEC_robustness.tex",
    "tabEC_scenarios.tex",
    "tabEC_sequential_full.tex",
    "tabEC_validation.tex"
]


def prepare(sources: Path, data: Path) -> None:
    """Read an existing source directory. Never overwrite a different local file."""
    for name, digest in INPUTS.items():
        path = sources / name
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {name}")
    for name in INPUTS:
        src = sources / name
        if name.endswith(".zip"):
            member = name[:-4]
            dest = data / "simoiu2019" / member[:-4] / member
            with zipfile.ZipFile(src) as z:
                if z.namelist() != [member]:
                    raise ValueError(f"Unexpected archive layout for {name}")
                with z.open(member) as stream:
                    transfer(stream, dest)
        else:
            with src.open("rb") as stream:
                transfer(stream, data / name)
    print(f"Verified and staged {len(INPUTS)} source files")


def transfer(stream, dest: Path) -> None:
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").digest() != hashlib.file_digest(stream, "sha256").digest():
                raise FileExistsError(f"Different local input at {dest}")
    else:
        with dest.open("xb") as f:
            shutil.copyfileobj(stream, f)


def verify(out: Path) -> None:
    with (out / "numbers.json").open(encoding="utf-8") as f:
        observed = json.load(f)
    bad = [k for k, v in EXPECT.items() if k not in observed or observed[k] is None or
           not math.isclose(observed[k], v, rel_tol=1e-8, abs_tol=1e-10)]
    for folder, names in (("figures", FIGURES), ("tables_tex", TABLES)):
        for name in names:
            p = out / folder / name
            if not p.is_file() or not p.stat().st_size:
                bad.append(name)
    if bad:
        raise SystemExit("Check failed for " + ", ".join(bad))
    print(f"Matched {len(EXPECT)} numerical targets. Found {len(FIGURES)} plots and {len(TABLES)} TeX files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sources", type=Path)
    mode.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.sources is not None:
        prepare(args.sources, args.data)
    else:
        verify(args.output)
