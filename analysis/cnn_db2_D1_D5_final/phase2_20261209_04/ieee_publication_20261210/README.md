# UHF partial discharge CNN publication assets

Start with `manuscript_results_package/ASSET_GALLERY.html`. Read `RESULTS_AND_DISCUSSION.md`, `METHODOLOGY.md`, `TABLES.md`, and `FIGURE_CAPTIONS.md` in that directory. Editable CSV and LaTeX tables are included. Machine-readable metrics, predictions and statistics remain in their respective directories.

Figures are independently laid out at 3.5 in (88.9 mm) and 7.16 in (approximately 182 mm) wide, with embedded TrueType fonts in vector PDFs and 650 dpi PNG exports. Insert the version matching the manuscript column width without shrinking it further. Captions are supplied separately. Colors are accompanied by line patterns or markers. Confusion matrices use raw counts and cell labels. No embedded results title claims a modification of earlier work.

The generic size and resolution targets follow IEEE Author Center guidance:
https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/
The chosen journal's template and submission instructions remain the final source for journal-specific requirements.

The audit uses saved predictions and checkpoint hashes. It performs no CNN fitting or inference. Development OOF and holdout results are distinct. Every waveform contains exactly five D1-D5 images. The statistics retain the planned 5,000-draw waveform-group bootstrap and exact McNemar/Holm comparisons. Detailed source manifests and internal model identifiers retain their original names for reproducibility; public labels use neutral model names.

Operational reconstruction details are preserved in provenance rather than presented as results of a different experiment. The original computer's exact split manifest was unavailable; the local split was reconstructed using recorded code, seeds and inventory order, then frozen before fitting. Aggregate count agreement does not certify equality with the unavailable manifest. Acquisition confounding and unverified specimen/session independence remain substantive limitations and are discussed explicitly.
