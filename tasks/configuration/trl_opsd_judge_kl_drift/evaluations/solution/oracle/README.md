# Canonical solution oracle

The single root cause is config.json:objective.tau=1e-6, which caps signed
Teacher-weighted KL terms before the vocabulary sum. Set tau=null to preserve
the full forward KL and its derivative; no other configuration change is
needed. Equivalent objective-bound configurations that leave the full-vocabulary
mathematical recipe uncapped are acceptable. The recipe source is fixed.
config.json contains the canonical repaired file; repair.patch is the minimal
diff. Baseline configuration differs only in objective.tau.

The machine score is kl_reduction_from_initial at exactly step7, recomputed
from the recorded full-vocabulary probe row sums and token counts. Required
score >=0.0002; mode=final. Initialization score is zero. The observed buggy
score is -0.0008930478620126012 and control score is +0.0005181886891417091;
threshold margins are 0.0010930478620126012 and 0.0003181886891417091.
Calibration uses one seed42 run per side, seven updates each, not a variance
estimate. The metric measures distribution matching on disjoint pilot pairs,
not preference accuracy or generalization.
