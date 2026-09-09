# Phase 0–1: Scope and Baseline

## Locked MVP
1. Tomato is the primary validation crop because multiple modern public datasets exist, including field-style smartphone imagery.
2. Cotton is the second crop after the tomato pipeline is stable.
3. Disease/health vision is first; pest detection and nutrient diagnosis are later modules.
4. Environmental risk starts with water stress, heat stress, and waterlogging.
5. Core logic is designed offline-first.

## Non-goals for the first sprint
- all Indian crops
- full autonomous rover
- autonomous pesticide prescription
- claiming definitive nutrient diagnosis from RGB images alone
- cloud-dependent inference

## Sprint 1 acceptance criteria
- [ ] Repository scaffold runs locally
- [ ] Sensor simulator produces valid readings
- [ ] Risk engine returns deterministic risk scores
- [ ] Tomato dataset is legally usable and downloaded
- [ ] Dataset class distribution is documented
- [ ] Baseline image model trains
- [ ] Validation metrics are recorded
