# Edited final report

This is an edited workspace copy of the source supplied in `~/Downloads/CS230_Final_Report/`. The original files are unchanged. The supplied bibliography and NeurIPS style are preserved.

Build from this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

`CS230_Final_Report_edited.pdf` is the compiled preview. `CS230_Final_Report_edited_sources.zip` contains the editable source and its dependencies for upload to Overleaf.

The report follows the CS230 template with five pages of main text. Contributions, AI disclosure and references follow on page six. Reese's individual contribution still requires confirmation.

Figure 1 combines the forecasting task and evaluation design with the pretraining and recurrent architecture diagrams. The two tables report the chronological splits and held-out results. The revision uses existing figures and recorded results.

## Figure assets

The manuscript embeds `figures/figure_overview.pdf`. The source bundle also contains its editable SVG and PNG preview along with the original six figures.

Regenerate the assets with Python and Matplotlib 3.11.2:

```sh
python figures/make_figures.py
```

The four JSON files in `figures/` preserve the full-precision development and test result extracts, with hashes identifying their original saved reports. The generator reads these summaries and does not load player-level predictions, refit models, recompute forecast errors or rerun evaluation. Figure 6 averages already-recorded seed MAEs in the extract. The source ZIP includes every asset, data extract and the generation script.
