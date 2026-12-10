# Literature basis and claim boundaries

Bibliographic details and scope were checked against publisher pages, original articles or institutional copies on 10 December 2026. The mappings below distinguish established methods from this study's proposed application. This is a focused methodological review, not a systematic review of every PD classifier.

## Factorial contrasts, uncertainty and compositions

1. **B. L. Welch**, “The Generalization of ‘Student's’ Problem when Several Different Population Variances are Involved,” *Biometrika*, 34(1–2), 28–35, 1947. [Publisher and DOI](https://doi.org/10.1093/biomet/34.1-2.28). Supports unequal-variance mean inference. Our extension to independent cell means uses the variance of a fixed linear contrast; it does not repair dependence between unrecorded sessions.

2. **F. E. Satterthwaite**, “An Approximate Distribution of Estimates of Variance Components,” *Biometrics Bulletin*, 2(6), 110–114, 1946. [Verified bibliographic record](https://pubmed.ncbi.nlm.nih.gov/20287815/). Supports the approximate degrees of freedom for a weighted sum of estimated variances. The seven factorial weights and diagonal dominance identity are explicitly derived in our protocol rather than attributed to this paper.

3. **Olive Jean Dunn**, “Multiple Comparisons among Means,” *Journal of the American Statistical Association*, 56(293), 52–64, 1961. [DOI](https://doi.org/10.1080/01621459.1961.10482090). Supports simultaneous mean-comparison practice. Our four primary diagonal intervals use Bonferroni alpha/4; secondary family sizes are frozen separately. Coverage is conditional on valid cell-level standard errors.

4. **Sture Holm**, “A Simple Sequentially Rejective Multiple Test Procedure,” *Scandinavian Journal of Statistics*, 6(2), 65–70, 1979. [Original article record](https://www.jstor.org/stable/4615733). Supports family-wise control by the sequentially rejective method. It applies to the declared 336-test regime families, not a retrospectively chosen subset of favorable results.

5. **Zheng Fang and Andres Santos**, “Inference on Directionally Differentiable Functions,” *The Review of Economic Studies*, 86(1), 377–412, 2019. [DOI](https://doi.org/10.1093/restud/rdy049). Establishes why standard bootstrap arguments require care for nonsmooth functions. We do not implement their alternative bootstrap method; we label the absolute-contrast percentile interval descriptive and base dominance on simultaneous linear diagonal intervals.

6. **John Aitchison**, “The Statistical Analysis of Compositional Data,” *Journal of the Royal Statistical Society: Series B (Methodological)*, 44(2), 1982. [DOI](https://doi.org/10.1111/j.2517-6161.1982.tb01195.x). Supports recognizing proportions as constrained compositions. Our component-wise contrasts use family-wise adjustment; they are not five independent tests of unrelated quantities. The fixed logistic baseline omits D5; it is not a claim of invariant compositional regression or an optimized log-ratio representation.

## Wavelet definitions and electrical engineering relevance

7. **Ingrid Daubechies**, “Orthonormal Bases of Compactly Supported Wavelets,” *Communications on Pure and Applied Mathematics*, 41(7), 909–996, 1988. [DOI](https://doi.org/10.1002/cpa.3160410705). Establishes the compact-support orthonormal wavelet construction and support/regularity trade-offs. It supports db2 as a reasonable compact fixed basis, not the optimal basis for the present CNN.

8. **Osvaldo A. Rosso, Susana Blanco, Juliana Yordanova, Vasil Kolev, Alejandra Figliola, Martin Schürmann and Erol Başar**, “Wavelet Entropy: A New Tool for Analysis of Short Duration Brain Electrical Signals,” *Journal of Neuroscience Methods*, 105(1), 65–75, 2001. [DOI](https://doi.org/10.1016/S0165-0270(00)00356-3). Defines relative wavelet energy and entropy in an EEG setting. Our five-detail-only normalization is explicitly defined and applied to UHF recordings; the paper does not establish causal insulation material effects or a universal PD entropy biomarker.

9. **X. Ma, C. Zhou and I. J. Kemp**, “Interpretation of Wavelet Analysis and Its Application in Partial Discharge Detection,” *IEEE Transactions on Dielectrics and Electrical Insulation*, 9(3), 446–457, 2002. [DOI](https://doi.org/10.1109/TDEI.2002.1007709), [original institutional copy](https://eprints.lancs.ac.uk/id/eprint/34928/1/2002_ieee_t%26des_paper.pdf). Supports wavelet treatment of transient PD signals and application-dependent basis selection. Its pulse detection/denoising examples do not establish the best CNN input basis, decomposition depth, or DWT-CWT classifier architecture. Our denoising remains disabled.

10. **A. Krivda**, “Automated Recognition of Partial Discharges,” *IEEE Transactions on Dielectrics and Electrical Insulation*, 2(5), 796–821, 1995. [Original institutional copy](https://repository.tudelft.nl/file/File_d2465b61-9a34-43b6-b74e-adebc5327dcc?preview=1). Reviews PD feature extraction and automated classification. It motivates conventional descriptor comparisons; our energy/entropy logistic pipeline and binary material target are study-specific applications, not reproductions of a previously validated material classifier.

## Dependence, selection and scientific ML reporting

11. **David R. Roberts, Volker Bahn, Simone Ciuti, Mark S. Boyce, Jane Elith, Gurutzeta Guillera-Arroita, Severin Hauenstein, José J. Lahoz-Monfort, Boris Schröder, Wilfried Thuiller, David I. Warton, Brendan A. Wintle, Florian Hartig and Carsten F. Dormann**, “Cross-validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure,” *Ecography*, 40, 913–929, 2017. [DOI](https://doi.org/10.1111/ecog.02881). Supports matching validation units to data dependence. Grouping waveform views is our application; it does not establish independence of specimens whose identities are unavailable.

12. **Gavin C. Cawley and Nicola L. C. Talbot**, “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,” *Journal of Machine Learning Research*, 11, 2079–2107, 2010. [Journal article](https://jmlr.org/papers/v11/cawley10a.html). Supports caution when model choices optimize a validation criterion. Our CNN OOF probabilities include validation-guided stopping/checkpoint choice; the subsequent descriptor comparison is exploratory rather than an untouched nested-CV benchmark.

13. **Robert Geirhos, Jörn-Henrik Jacobsen, Claudio Michaelis, Richard Zemel, Wieland Brendel, Matthias Bethge and Felix A. Wichmann**, “Shortcut Learning in Deep Neural Networks,” *Nature Machine Intelligence*, 2, 665–673, 2020. [DOI](https://doi.org/10.1038/s42256-020-00257-z). Motivates examining acquisition-related separability. The reproduced diagnostic scores identify a risk, not proof that a particular CNN exploits a measured shortcut or that it has been removed.

14. **Sayash Kapoor and Arvind Narayanan**, “Leakage and the Reproducibility Crisis in Machine-learning-based Science,” *Patterns*, 4, 100804, 2023. [DOI](https://doi.org/10.1016/j.patter.2023.100804). Supports explicit leakage and evaluation audits. Train-only scaling and frozen folds are our safeguards; exact-hash exclusion alone does not establish external validity.

15. **Sayash Kapoor, Emily M. Cantrell, Kenny Peng, Thanh Hien Pham, Christopher A. Bail, Odd Erik Gundersen, Jake M. Hofman, Jessica Hullman, Michael A. Lones, Momin M. Malik, Priyanka Nanayakkara, Russell A. Poldrack, Inioluwa Deborah Raji, Michael Roberts, Matthew J. Salganik, Marta Serra-Garcia, Brandon M. Stewart, Gilles Vandewiele and Arvind Narayanan**, “REFORMS: Consensus-based Recommendations for Machine-learning-based Science,” *Science Advances*, 10(18), eadk3452, 2024. [DOI](https://doi.org/10.1126/sciadv.adk3452). Supports transparent disclosure of data, evaluation, uncertainty and reproducibility. Our protocol timing, feature configurations, complete comparisons and claim/evidence matrix implement those reporting principles; compliance is not a guarantee of generalization.

## Method-to-reference mapping

- Fixed linear cell contrasts and variance approximation: references 1–2; the orthogonal decomposition and diagonal identity are algebra derived in `STUDY_PROTOCOL.md`.
- Simultaneous diagonal intervals and adjusted pointwise tests: references 3–4; distinct families were frozen before new results.
- Absolute-value contrast caution: reference 5; no unsupported significance claim from the descriptive percentile interval alone.
- Relative energy and entropy: references 6–8; component dependence and detail-only normalization are explicit.
- Compact db2 and PD relevance: references 7, 9–10; sensitivity is not optimization.
- Grouped folds, train-only scaling and post-CNN benchmark limitations: references 11–12, 14.
- Acquisition diagnostics and cautious interpretation: references 13–14; no causal or CNN-attribution claim follows.
- Complete scientific reporting and reproducibility: reference 15, supported by the artifact manifest and verification report.
