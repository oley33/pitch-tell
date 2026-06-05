# PitchTell — Project Context

This is a computer vision pipeline for detecting pitcher pitch-tipping.
Build incrementally in this order:
1. Pose extraction + feature CSV export (validate this works before proceeding)
2. Keyframe detection
3. Statistical analysis layer
4. Report generation
5. Video annotation

Never use a neural net classifier for tip detection — use Mann-Whitney U + effect size only.
All statistical choices must be commented explaining why that method was chosen.
The quality report is mandatory and non-optional.