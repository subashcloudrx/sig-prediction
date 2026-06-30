import requests
import time
import threading

# ── Test cases ────────────────────────────────────────────────────────────────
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
results = {}  # shared dict to store results from each thread


def send_request(index, case):
    """Send a single request and store the result."""
    start = time.time()
    try:
        response = requests.post(API_URL, json=case)
        elapsed  = round(time.time() - start, 2)

        if response.status_code == 200:
            data = response.json()
            results[index] = {
                "status"    : "ok",
                "elapsed"   : elapsed,
                "drug"      : case["drug"][:55],
                "input"     : case["sig"][:55],
                "predicted" : data["predicted_sig"],
                "confidence": data["confidence"],
            }
        else:
            results[index] = {"status": "error", "elapsed": elapsed, "detail": response.text}

    except Exception as e:
        results[index] = {"status": "error", "elapsed": 0, "detail": str(e)}


def run_concurrent_test(num_concurrent):
    print(f"\n{'=' * 70}")
    print(f"Concurrent test — {num_concurrent} simultaneous requests")
    print(f"{'=' * 70}")

    cases   = test_cases[:num_concurrent]
    threads = []

    # launch all threads at the same time
    wall_start = time.time()
    for i, case in enumerate(cases):
        t = threading.Thread(target=send_request, args=(i, case))
        threads.append(t)

    for t in threads:
        t.start()

    for t in threads:
        t.join()

    wall_time = round(time.time() - wall_start, 2)

    # print results in order
    for i in range(num_concurrent):
        r = results.get(i, {})
        if r.get("status") == "ok":
            print(f"\n[{i+1}] ✓ {r['elapsed']}s")
            print(f"  Drug      : {r['drug']}")
            print(f"  Input     : {r['input']}")
            print(f"  Predicted : {r['predicted']}")
            print(f"  Confidence: {r['confidence']}")
        else:
            print(f"\n[{i+1}] ✗ Error: {r.get('detail')}")

    elapsed_list = [results[i]["elapsed"] for i in range(num_concurrent) if results.get(i, {}).get("status") == "ok"]
    print(f"\n{'─' * 70}")
    print(f"Wall clock time : {wall_time}s  (total time from first to last response)")
    print(f"Average per req : {round(sum(elapsed_list)/len(elapsed_list), 2)}s")
    print(f"Fastest         : {min(elapsed_list)}s")
    print(f"Slowest         : {max(elapsed_list)}s")
    print(f"{'=' * 70}")

    results.clear()


if __name__ == "__main__":
    # Test with 5 concurrent requests
    run_concurrent_test(5)

    time.sleep(1)

    # Test with 10 concurrent requests
    run_concurrent_test(10)
