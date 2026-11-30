# IKT466 Overleaf Report Package

To compile this report in Overleaf, upload a ZIP of this repository (or sync directly from GitHub) via **New Project → Upload Project**, set `main.tex` as the main document, and compile using **pdfLaTeX** (with BibTeX handled automatically). The repository is self-contained and bundles all chapters, appendices, tables, figures, bibliography entries, evidence extracts, and University of Agder cover assets required for typesetting.

## Project Scope
This report investigates four-class topic classification on AG News under reproducible, severity-controlled transpositions of adjacent interior letters. Within a fixed budget of 20,000 labeled training articles, we compare a word and bigram TF-IDF logistic regression baseline (*Word TF-IDF LR*) against a word-level convolutional neural network (*Word CNN*) and a character-fragment-enriched convolutional network (*Subword CNN*), with exploratory screening results and a seed-42 schedule control recorded in Chapter 4 and Appendix A. Two focused investigations evaluate (1) classification sensitivity across progressive spelling-swap targets (0%, 5%, 10%, and 20%) and (2) the effect of static training-time swap augmentation (replacing 50% of training articles per class at the 10% swap target).

## Repository Layout
- `main.tex`: Master LaTeX document.
- `config/`: Package preamble (`preamble.tex`) and report metadata (`metadata.tex`).
- `frontmatter/`: University of Agder title page (`titlepage.tex`) and abstract (`abstract.tex`).
- `chapters/`: Chapters 1–7 covering Introduction, Background, Methodology, Experimental Design, Results, Discussion, and Conclusion.
- `appendices/`: Detailed model configurations and seed-level/follow-up tables (`a_decision_register.tex`), plus reproducibility notes and AI assistance disclosure (`c_reproducibility.tex`).
- `figures/`, `tables/`, `data/`: Precomputed vector PDF figures, LaTeX table fragments, and verified JSON/CSV experimental outputs.
- `project_requirements.pdf`: Official five-page IKT466 course project specification.
- `template/`: Attributed University of Agder template source and cover assets (see `TEMPLATE_PROVENANCE.md`).

## Verification, Figures, and Follow-up Checks
The LaTeX build uses the saved figures and tables. Submit the experimental code archive, `IKT466_Project_Submission.zip`, alongside the report.

Extract the code archive and install its pinned dependencies as described in its README. Run these commands from the extracted folder using that Python environment.

| Command | Check |
|---|---|
| `python main.py verify --replay` | Verify the saved metrics and replay a sample from the three main models. |
| `python main.py verify --full --seeds 42 43 44 --training both` | Replay all main-model test predictions, the two extra 20% draws, and the seed-42 confirmation predictions. |
| `python main.py verify --full --models scheduled-word-cnn --training both` | Replay both seed-42 schedule-control fits. |
| `python source/analyze_review_evidence.py --output runs/report_analysis.json` | Recompute the augmentation intervals and error diagnostics. |

The original tests are in `source/tests/` in the code archive. The report's follow-up summaries are in `data/review_inference_summary.json` and `data/review_saved_analysis.json` in this repository.
