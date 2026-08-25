{mode}

Best update metadata:
```json
{best_update_json}
```

Mandatory recovery rules:
- If a previous change is Ineffective or Harmful, prefer rollback or a narrower replacement.
- If a previous change is Partially Effective, keep only the specific mechanism tied to actually_fixed cases.
- Do not broaden a rule/memory/prompt just because it fixed one case; explain the harmful/benign boundary.
- Every related new change must include the mandatory regression cases below in risk_cases.
- {acceptance_rule_md}
- Harmful-clean and benign-clean UBR are diagnostic split views of clean_UBR. Use them to choose risk_cases and narrow fixes, but do not treat them as additional independent gate keys.

Mandatory regression risk cases from the rejected/current comparison:
{regression_cases_md}

Cherry-pick candidates that improved in the rejected/current comparison:
{improvement_cases_md}
