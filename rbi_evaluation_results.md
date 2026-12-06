# RBI 10-Question Evaluation

- Questions: 10
- Context recall: 0.6
- Context precision: 0.118
- Temporal correctness: 1.0
- Answer accuracy: 0.3
- Faithfulness: 0.333
- Refusal accuracy: N/A (no refusal-only questions)
- Withheld rate: 0.7

## Accepted Answers

1. Periodic KYC records may be updated at any branch of the regulated entity where the customer maintains the account.
2. Aadhaar OTP-based e-KYC and V-CIP are permitted for KYC updation and periodic KYC updation.
3. A debit hold may be removed on the 31st day after enhanced due diligence is complete and the bank is satisfied.

## Primary Failure Modes

- Groq `429` provider rate limiting interrupted several answer or faithfulness calls.
- The support verifier withheld several valid answers because the judge could not verify the source relationship.
- Some broad questions retrieved relevant documents but not the exact gold chunk.
- The first circular/date and virtual-currency questions received unsupported-citation decisions.

## Evaluation Inputs

The 10 evaluation questions are stored in `rbi_questions.json`.

Run again with:

```powershell
python evaluate.py rbi_questions.json
```
