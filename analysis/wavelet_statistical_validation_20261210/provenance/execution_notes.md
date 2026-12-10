# Execution notes

The first Study D invocation stopped in metric formatting because recall_score defaulted to a binary scalar. The formatter was fixed to request both class recalls explicitly. No design, feature or classifier setting changed. The stage was restarted; no partial stage exports were used.

The paired sensitivity table point-estimate formatter was adjusted to export the direct observed contrast difference rather than the mean bootstrap difference. Bootstrap draws, intervals and all inference families were unchanged.

A report-script edit exposed a Windows BOM decoding mismatch; its UTF-8 prefix was normalized before regenerating reports. Numerical analysis files and the frozen protocol were unaffected.
