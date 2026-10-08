#!/usr/bin/env python3
"""
Example 09: Differential Privacy & Encrypted Columnar Analytics.
Demonstrates privacy-preserving statistical queries on sensitive salary data using
the Laplace mechanism with mathematical (ε, δ)-differential privacy guarantees.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import openkl as okl
from openkl.crypto import AESGCMColumnCrypto


def main():
    print("=== Example 09: Differential Privacy & Encrypted Analytics ===")
    rng = np.random.default_rng(42)

    n_employees = 10_000
    # Sensitive employee salary data ($60k - $250k)
    salaries = rng.normal(loc=135_000.0, scale=35_000.0, size=n_employees).astype(np.float64)
    salaries = np.clip(salaries, 60_000.0, 250_000.0)

    departments = rng.choice(["Engineering", "Sales", "Legal", "Executive"], size=n_employees)

    df_hr = okl.DataFrame({
        "emp_id": np.arange(n_employees),
        "department": departments,
        "salary": salaries,
    })

    print(f"Loaded sensitive HR dataset with {len(df_hr):,} employee records.")

    # 1. Ground Truth Statistics (Not safe for public disclosure)
    true_mean_salary = float(df_hr["salary"].mean())
    true_sum_salary = float(df_hr["salary"].sum())
    print(f"\nGround Truth Exact Mean Salary: ${true_mean_salary:,.2f}")
    print(f"Ground Truth Exact Total Spend: ${true_sum_salary:,.2f}")

    # 2. Differential Privacy Reporting with ε = 0.5 (Strict Privacy Budget)
    # Bounds: salary range [$60,000, $250,000]
    bounds = (60_000.0, 250_000.0)
    epsilon = 0.5

    dp_mean = df_hr.crypto.dp_mean("salary", epsilon=epsilon, bounds=bounds)
    dp_sum = df_hr.crypto.dp_sum("salary", epsilon=epsilon, bounds=bounds)
    dp_count = df_hr.crypto.dp_count("salary", epsilon=epsilon)

    print(f"\nPrivacy-Preserving (ε = {epsilon}) Differentially Private Results:")
    print(f"  • DP Estimated Mean Salary : ${dp_mean:,.2f} (Error: {abs(dp_mean - true_mean_salary)/true_mean_salary*100:.2f}%)")
    print(f"  • DP Estimated Total Spend : ${dp_sum:,.2f} (Error: {abs(dp_sum - true_sum_salary)/true_sum_salary*100:.2f}%)")
    print(f"  • DP Estimated Headcount   : {dp_count:,} (True: {n_employees:,})")

    # 3. Column-Level AES-256-GCM Encryption
    key = AESGCMColumnCrypto.generate_key()
    nonce = AESGCMColumnCrypto.generate_nonce()
    encrypted_payload = df_hr.crypto.encrypt("salary", key, nonce)

    print(f"\nColumn-Level AES-256-GCM Encryption:")
    print(f"  Ciphertext bytes: {len(encrypted_payload['ciphertext']):,} bytes")
    print(f"  Auth Tag        : {encrypted_payload['auth_tag'].hex()}")

    # Decrypt and verify
    decrypted_arr = AESGCMColumnCrypto.decrypt_column(encrypted_payload, key)
    assert np.allclose(decrypted_arr, salaries)
    print("  Decryption and authentication tag match verified 100%.")

    print("\nFinished successfully.")


if __name__ == "__main__":
    main()
