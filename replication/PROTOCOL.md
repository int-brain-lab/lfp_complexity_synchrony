# Replication with a frozen model (written before any replication recording was extracted)
Model: `frozen_model.json`. z(LZC) = a + b * z(population CV); fitted on the 16 discovery sessions, never refitted.
**Recordings.** Every probe of the lfpack v05 brain-wide-map file not used in discovery with >=40 good isocortical channels, >=4 of them
in layer 1-2/3, >=150 immobile post-task epochs (4 s), and >=30 isocortical units passing the discovery unit criteria. No selection on sleep, LZC or CV.
**Primary set.** Mice that are not among the 12 discovery mice. Remaining probes of discovery mice are reported separately.
**Primary outcome.** R2 of the frozen model for 12-s LZC in immobile post-task epochs; mouse means, two-sided Wilcoxon against 0.
Replicated if the median R2 is > 0 with p < 0.05. The size is then compared with discovery (0.42).
**Secondary.** Spearman rho (scale-free); 4-s LZC, 1/f slope, bipolar LZC, phase-normalised LZC; sessions with >=30 scored NREM epochs
against sessions with fewer (labels used only for this split, never for the test).
Processing as in p01/p04, except that units and channels are restricted to Allen isocortex.

**Addendum (before any replication result was looked at; prompted by González et al. 2023, PLOS ONE, who attribute the sleep loss of LFP
complexity entirely to DOWN states).** Test whether graded synchrony matters without OFF periods: Spearman rho between population CV and LZC in
(i) immobile epochs with no OFF period in the pooled population, (ii) immobile epochs labelled Wake with no OFF period, 4-s LZC (no window overlap with
neighbouring epochs) as well as 12-s LZC. At least 60 epochs per recording. If DOWN states explain everything, rho should be about 0.
