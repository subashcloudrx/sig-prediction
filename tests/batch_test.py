import requests
import time

# ── Test cases from real dataset ──────────────────────────────────────────────
test_cases = [
    {"drug": "Syringe (Insulin) 1cc with 28g 1 inch needle",             "sig": "for use with hCG LH supp"},
    {"drug": "Ganirelix Acetate Subcutaneous Solution 250 MCG/0.5ML",    "sig": "Inject 250 mcg subcutaneously at the same time each night WHEN directed to begin"},
    {"drug": "Vivelle-Dot 0.1 mg/24 hours film, extended release",       "sig": "2 q 3 days"},
    {"drug": "needle (disp) 22 G 22 gauge x 1 1/2\"",                   "sig": "as directed; Use to Inject IM injection as directed"},
    {"drug": "Lupron Trigger 1mg/0.2ml",                                  "sig": "Inject 4mg (80 IU) subq when directed. Repeat 12 hours later. Keep refrigerated."},
    {"drug": "Prometrium Oral Capsule 200 MG",                            "sig": "1 PO TID when directed"},
    {"drug": "Gonal-F RFF Redi-Ject 300 unit/0.48 mL",                  "sig": "Inject 1 mg below the skin daily; 75IU SQ as directed by care team."},
    {"drug": "Doxycycline Hyclate 100 mg capsule",                        "sig": "TAKE 100MG PO BID"},
    {"drug": "Clomid Oral Tablet 50 MG",                                  "sig": "take 2 (100mg total) PO Until triggered"},
    {"drug": "Metformin 500mg",                                            "sig": "Take 1 tablet by mouth twice daily with meals"},
]

API_URL = "http://127.0.0.1:8000/predict"


def run_batch_test():
    print("=" * 70)
    print(f"Running batch test — {len(test_cases)} sigs")
    print("=" * 70)

    total_time = 0

    for i, case in enumerate(test_cases, 1):
        start = time.time()

        try:
            response = requests.post(API_URL, json=case)
            elapsed  = round(time.time() - start, 2)
            total_time += elapsed

            if response.status_code == 200:
                data = response.json()
                print(f"\n[{i}] ✓ {elapsed}s")
                print(f"  Drug      : {case['drug'][:60]}")
                print(f"  Input Sig : {case['sig'][:60]}")
                print(f"  Predicted : {data['predicted_sig']}")
                print(f"  Confidence: {data['confidence']}")
            else:
                print(f"\n[{i}] ✗ Error {response.status_code}: {response.text}")

        except Exception as e:
            print(f"\n[{i}] ✗ Failed: {e}")

    avg_time = round(total_time / len(test_cases), 2)
    print("\n" + "=" * 70)
    print(f"Total time : {round(total_time, 2)}s")
    print(f"Average    : {avg_time}s per request")
    print("=" * 70)


if __name__ == "__main__":
    run_batch_test()
