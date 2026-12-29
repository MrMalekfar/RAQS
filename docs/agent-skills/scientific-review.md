# Scientific review playbook

Inputs: issue, baseline commit, relevant source and profiles, model contract,
reference data, expected observable and acceptance criterion.

1. Trace profile → configuration → operators → solver → observable → result.
2. Verify state/array ordering, units, phase, conventions and factors.
3. Check applicable physical limits and independent operator/solver/reference
   methods. Preserve reference hashes, seeds and thresholds during diagnosis.
4. Record the tested revision, commands and actual outcomes. Distinguish
   theory, numerical verification, approximate comparison and experimental
   validation. Explain assumptions, uncertainty and unsupported regimes.
5. Request separate review of any change to scientific contracts or
   acceptance criteria. Leave missing evidence pending.

Completion: reproducible review evidence linked from the issue/PR and scoped
to the feature being accepted.
