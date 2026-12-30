"""Clearly labelled synthetic financial transaction generator for development and demo only."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

LOCATIONS_AND_IPS: list[tuple[str, str, str]] = [
    ("New York, US", "198.51.10", "US"),
    ("San Francisco, US", "198.51.20", "US"),
    ("Chicago, US", "198.51.30", "US"),
    ("Austin, US", "198.51.40", "US"),
    ("London, UK", "203.0.113", "UK"),
    ("Toronto, CA", "192.0.2", "CA"),
    ("Frankfurt, DE", "198.18.10", "DE"),
    ("Singapore, SG", "198.18.20", "SG"),
    ("Tokyo, JP", "198.18.30", "JP"),
    ("Lagos, NG", "198.19.40", "NG"),
    ("Bucharest, RO", "198.19.50", "RO"),
]

DEVICES: list[tuple[str, str]] = [
    ("iPhone 15 Pro / iOS 18", "mobile"),
    ("Samsung Galaxy S24 / Android 15", "mobile"),
    ("MacBook Pro / Chrome 131", "desktop"),
    ("Windows 11 / Edge 131", "desktop"),
    ("iPad Air / Safari 18", "tablet"),
    ("Linux / Firefox 133", "desktop"),
    ("Headless Chromium / Automated", "bot_emulator"),
]

MERCHANT_CATEGORIES: list[tuple[str, list[str]]] = [
    ("groceries", ["MRC-GROC-01", "MRC-GROC-02", "MRC-GROC-03"]),
    ("restaurants", ["MRC-DIN-01", "MRC-DIN-02", "MRC-DIN-03"]),
    ("utilities", ["MRC-UTIL-01", "MRC-UTIL-02"]),
    ("travel", ["MRC-TRV-01", "MRC-TRV-02", "MRC-TRV-03"]),
    ("retail", ["MRC-RET-01", "MRC-RET-02", "MRC-RET-03"]),
    ("electronics", ["MRC-ELC-01", "MRC-ELC-02"]),
    ("digital_goods", ["MRC-DIG-01", "MRC-DIG-02"]),
    ("luxury_retail", ["MRC-LUX-01", "MRC-LUX-02"]),
    ("crypto_exchange", ["MRC-CRP-01", "MRC-CRP-02"]),
]

PAYMENT_METHODS: tuple[str, ...] = (
    "credit_card",
    "debit_card",
    "digital_wallet",
    "wire_transfer",
    "crypto_gateway",
)


def generate_synthetic_transactions(
    n_transactions: int = 20000,
    n_customers: int = 320,
    fraud_rate: float = 0.028,
    seed: int = 42,
    include_noise_and_nulls: bool = True,
) -> pd.DataFrame:
    """
    Generate a clearly labelled synthetic demo financial dataset.

    IMPORTANT: For development and demonstration only. Never represent these
    simulated transactions as real banking or public Kaggle records.
    """
    rng = np.random.default_rng(seed)
    start_time = datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
    horizon_seconds = 45 * 24 * 3600

    # Build authentic baseline customer profiles
    customers: list[dict[str, Any]] = []
    home_pool = LOCATIONS_AND_IPS[:8]
    for idx in range(n_customers):
        home_loc, home_ip_prefix, home_country = home_pool[idx % len(home_pool)]
        primary_device, primary_dev_type = DEVICES[int(rng.integers(0, 5))]
        secondary_device, secondary_dev_type = DEVICES[int(rng.integers(0, 5))]
        customers.append(
            {
                "customer_id": f"CUST-{1000 + idx:04d}",
                "home_loc": home_loc,
                "home_ip_prefix": home_ip_prefix,
                "home_country": home_country,
                "primary_device": primary_device,
                "primary_dev_type": primary_dev_type,
                "secondary_device": secondary_device,
                "secondary_dev_type": secondary_dev_type,
                "avg_log_amount": float(rng.uniform(3.4, 5.2)),  # ~$30 to ~$180 median
                "std_log_amount": float(rng.uniform(0.40, 0.72)),
                "peak_hour": int(rng.integers(9, 21)),
                "preferred_pm": str(rng.choice(["credit_card", "debit_card", "digital_wallet"], p=[0.5, 0.3, 0.2])),
            }
        )

    rows: list[dict[str, Any]] = []
    n_fraud_target = max(int(n_transactions * fraud_rate), 50)
    n_normal = n_transactions - n_fraud_target

    # 1. Generate normal background stream (with realistic mild noise)
    normal_times = np.sort(rng.uniform(0, horizon_seconds, size=n_normal))
    for i, t_sec in enumerate(normal_times):
        cust = customers[int(rng.integers(0, n_customers))]
        ts = start_time + timedelta(seconds=float(t_sec))
        # Adjust hour gently toward customer's typical waking hours
        hour_offset = int(round(rng.normal(0, 3.2)))
        target_hour = (cust["peak_hour"] + hour_offset) % 24
        ts = ts.replace(hour=target_hour)

        amount = float(np.exp(rng.normal(cust["avg_log_amount"], cust["std_log_amount"])))
        amount = round(float(np.clip(amount, 1.50, 4500.0)), 2)

        # Occasional genuine deviations (travel, new device, high purchase)
        if rng.random() < 0.04:
            loc, ip_pref, ip_country = LOCATIONS_AND_IPS[int(rng.integers(0, 9))]
        else:
            loc, ip_pref, ip_country = cust["home_loc"], cust["home_ip_prefix"], cust["home_country"]

        if rng.random() < 0.03:
            dev, dev_type = DEVICES[int(rng.integers(0, 6))]
        elif rng.random() < 0.20:
            dev, dev_type = cust["secondary_device"], cust["secondary_dev_type"]
        else:
            dev, dev_type = cust["primary_device"], cust["primary_dev_type"]

        cat_idx = int(rng.choice(len(MERCHANT_CATEGORIES), p=[0.24, 0.20, 0.10, 0.09, 0.18, 0.08, 0.06, 0.03, 0.02]))
        cat_name, merchants = MERCHANT_CATEGORIES[cat_idx]
        merchant_id = merchants[int(rng.integers(0, len(merchants)))]

        pm = cust["preferred_pm"] if rng.random() < 0.85 else str(rng.choice(PAYMENT_METHODS, p=[0.35, 0.25, 0.25, 0.10, 0.05]))
        ip_addr = f"{ip_pref}.{int(rng.integers(1, 254))}"
        tx_status = "failed" if rng.random() < 0.018 else "completed"

        rows.append(
            {
                "transaction_id": f"TXN-SIM-{i:06d}",
                "customer_id": cust["customer_id"],
                "amount": amount,
                "timestamp": ts,
                "merchant_id": merchant_id,
                "merchant_category": cat_name,
                "payment_method": pm,
                "device_info": dev,
                "device_type": dev_type,
                "location": loc,
                "ip_address": ip_addr,
                "ip_country": ip_country,
                "home_country": cust["home_country"],
                "tx_status": tx_status,
                "is_fraud": 0,
                "fraud_pattern": "none",
                "dataset_source": "synthetic_demo",
            }
        )

    # 2. Inject realistic fraud attacks (after day 4 so customers have real history!)
    tx_counter = n_normal
    while tx_counter < n_transactions:
        cust = customers[int(rng.integers(0, n_customers))]
        attack_t = float(rng.uniform(4 * 24 * 3600, horizon_seconds - 3600))
        attack_type = str(rng.choice(["account_takeover", "card_testing", "spending_spike", "stealth"], p=[0.35, 0.25, 0.25, 0.15]))

        if attack_type == "card_testing":
            burst_len = min(int(rng.integers(2, 5)), n_transactions - tx_counter)
            foreign_loc, foreign_ip, foreign_ctry = LOCATIONS_AND_IPS[int(rng.integers(6, len(LOCATIONS_AND_IPS)))]
            dev, dev_type = DEVICES[int(rng.integers(4, len(DEVICES)))]
            for b in range(burst_len):
                ts = start_time + timedelta(seconds=attack_t + b * float(rng.uniform(45, 240)))
                is_failed_probe = b < burst_len - 1 and rng.random() < 0.70
                rows.append(
                    {
                        "transaction_id": f"TXN-SIM-{tx_counter:06d}",
                        "customer_id": cust["customer_id"],
                        "amount": round(float(rng.uniform(2.0, 48.0) if b < burst_len - 1 else rng.uniform(180.0, 1400.0)), 2),
                        "timestamp": ts,
                        "merchant_id": "MRC-DIG-01" if b < burst_len - 1 else "MRC-ELC-01",
                        "merchant_category": "digital_goods" if b < burst_len - 1 else "electronics",
                        "payment_method": "credit_card",
                        "device_info": dev,
                        "device_type": dev_type,
                        "location": foreign_loc,
                        "ip_address": f"{foreign_ip}.{int(rng.integers(10, 240))}",
                        "ip_country": foreign_ctry,
                        "home_country": cust["home_country"],
                        "tx_status": "failed" if is_failed_probe else "completed",
                        "is_fraud": 1,
                        "fraud_pattern": "card_testing_burst",
                        "dataset_source": "synthetic_demo",
                    }
                )
                tx_counter += 1
        else:
            ts = start_time + timedelta(seconds=attack_t)
            base_amt = float(np.exp(cust["avg_log_amount"]))
            if attack_type == "account_takeover":
                ts = ts.replace(hour=int(rng.choice([1, 2, 3, 4, 23])))
                amount = round(base_amt * float(rng.uniform(4.5, 14.0)), 2)
                foreign_loc, foreign_ip, foreign_ctry = LOCATIONS_AND_IPS[int(rng.integers(7, len(LOCATIONS_AND_IPS)))]
                dev, dev_type = DEVICES[int(rng.integers(5, len(DEVICES)))]
                cat_name, merchants = MERCHANT_CATEGORIES[int(rng.choice([5, 7, 8]))]
                pm = str(rng.choice(["wire_transfer", "crypto_gateway", "credit_card"], p=[0.4, 0.3, 0.3]))
            elif attack_type == "spending_spike":
                amount = round(base_amt * float(rng.uniform(6.0, 18.0)), 2)
                # Sometimes familiar device (stolen unlocked session), new high-risk merchant
                if rng.random() < 0.5:
                    dev, dev_type = cust["primary_device"], cust["primary_dev_type"]
                    foreign_loc, foreign_ip, foreign_ctry = cust["home_loc"], cust["home_ip_prefix"], cust["home_country"]
                else:
                    dev, dev_type = DEVICES[int(rng.integers(3, 6))]
                    foreign_loc, foreign_ip, foreign_ctry = LOCATIONS_AND_IPS[int(rng.integers(4, len(LOCATIONS_AND_IPS)))]
                cat_name, merchants = MERCHANT_CATEGORIES[int(rng.choice([5, 6, 7, 8]))]
                pm = str(rng.choice(["crypto_gateway", "wire_transfer", "digital_wallet"]))
            else:  # stealth fraud (harder boundary)
                amount = round(base_amt * float(rng.uniform(1.8, 3.8)), 2)
                dev, dev_type = cust["primary_device"], cust["primary_dev_type"]
                foreign_loc, foreign_ip, foreign_ctry = LOCATIONS_AND_IPS[int(rng.integers(0, len(LOCATIONS_AND_IPS)))]
                cat_name, merchants = MERCHANT_CATEGORIES[int(rng.choice([4, 5, 6]))]
                pm = cust["preferred_pm"]

            rows.append(
                {
                    "transaction_id": f"TXN-SIM-{tx_counter:06d}",
                    "customer_id": cust["customer_id"],
                    "amount": round(float(np.clip(amount, 5.0, 25000.0)), 2),
                    "timestamp": ts,
                    "merchant_id": merchants[int(rng.integers(0, len(merchants)))],
                    "merchant_category": cat_name,
                    "payment_method": pm,
                    "device_info": dev,
                    "device_type": dev_type,
                    "location": foreign_loc,
                    "ip_address": f"{foreign_ip}.{int(rng.integers(10, 240))}",
                    "ip_country": foreign_ctry,
                    "home_country": cust["home_country"],
                    "tx_status": "completed",
                    "is_fraud": 1,
                    "fraud_pattern": attack_type,
                    "dataset_source": "synthetic_demo",
                }
            )
            tx_counter += 1

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").reset_index(drop=True)

    if include_noise_and_nulls and len(df) > 100:
        # Inject realistic missing optional metadata (~1%) to verify cleaning pipeline
        null_mask_dev = rng.random(len(df)) < 0.008
        null_mask_cat = rng.random(len(df)) < 0.005
        df.loc[null_mask_dev, "device_info"] = None
        df.loc[null_mask_cat, "merchant_category"] = None
        # Add a tiny duplicate slice so deduplication is exercised cleanly
        dups = df.sample(n=min(15, max(2, len(df) // 500)), random_state=seed)
        df = pd.concat([df, dups], ignore_index=True)

    return df


def generate_synthetic_creditcard_demo(
    n_rows: int = 12000,
    fraud_rate: float = 0.0045,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a clearly labelled synthetic demo dataset matching the ULB/Kaggle Credit Card
    schema (Time, V1..V28, Amount, Class) for development/EDA when creditcard.csv is absent.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n_rows * fraud_rate), 25)

    time_vals = np.sort(rng.uniform(0.0, 172800.0, size=n_rows))
    labels = np.zeros(n_rows, dtype=int)
    fraud_indices = rng.choice(n_rows, size=n_fraud, replace=False)
    labels[fraud_indices] = 1

    data: dict[str, Any] = {"Time": np.round(time_vals, 1)}
    for i in range(1, 29):
        col_vals = rng.normal(0.0, 1.0, size=n_rows)
        if i in (4, 11):
            col_vals[fraud_indices] += rng.normal(2.4, 0.9, size=n_fraud)
        elif i in (10, 12, 14, 17):
            col_vals[fraud_indices] -= rng.normal(2.8, 1.1, size=n_fraud)
        elif i in (2, 3, 7):
            col_vals[fraud_indices] += rng.normal(-1.4, 0.8, size=n_fraud)
        data[f"V{i}"] = np.round(col_vals, 6)

    amounts = np.exp(rng.normal(3.3, 1.15, size=n_rows))
    amounts[fraud_indices] = np.exp(rng.normal(4.3, 1.35, size=n_fraud))
    # Mix some small card-testing amounts into fraud
    small_probe_mask = rng.random(n_fraud) < 0.30
    amounts[fraud_indices[small_probe_mask]] = rng.uniform(0.5, 5.0, size=int(small_probe_mask.sum()))
    data["Amount"] = np.round(np.clip(amounts, 0.0, 25000.0), 2)
    data["Class"] = labels

    df = pd.DataFrame(data)
    if len(df) > 100:
        dups = df.sample(n=min(12, max(2, len(df) // 800)), random_state=seed)
        df = pd.concat([df, dups], ignore_index=True)
    return df.reset_index(drop=True)


def generate_synthetic_ieee_cis_demo(
    n_rows: int = 12000,
    fraud_rate: float = 0.035,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a clearly labelled synthetic demo dataset matching the IEEE-CIS schema
    (TransactionID, isFraud, TransactionDT, TransactionAmt, ProductCD, card1-6, addr1-2,
    email domains, DeviceType, DeviceInfo, V1-V12) when raw IEEE-CIS CSVs are absent.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n_rows * fraud_rate), 35)
    fraud_indices = set(rng.choice(n_rows, size=n_fraud, replace=False).tolist())
    is_fraud = np.array([1 if i in fraud_indices else 0 for i in range(n_rows)], dtype=int)

    tx_ids = np.arange(2987000, 2987000 + n_rows, dtype=np.int32)
    tx_dt = np.sort(rng.integers(86400, 86400 * 60, size=n_rows, dtype=np.int32))

    products = np.where(
        is_fraud == 1,
        rng.choice(["W", "C", "H", "R", "S"], size=n_rows, p=[0.28, 0.44, 0.14, 0.08, 0.06]),
        rng.choice(["W", "C", "H", "R", "S"], size=n_rows, p=[0.74, 0.11, 0.06, 0.06, 0.03]),
    )
    amt = np.where(
        is_fraud == 1,
        np.exp(rng.normal(4.8, 1.05, size=n_rows)),
        np.exp(rng.normal(4.0, 0.85, size=n_rows)),
    )
    amt = np.round(np.clip(amt, 1.0, 15000.0), 2)

    card1 = rng.integers(1000, 18000, size=n_rows, dtype=np.int32)
    card2 = rng.choice([111.0, 321.0, 490.0, 555.0, np.nan], size=n_rows, p=[0.25, 0.25, 0.25, 0.22, 0.03])
    card4 = rng.choice(["visa", "mastercard", "american express", "discover"], size=n_rows, p=[0.62, 0.28, 0.06, 0.04])
    card6 = np.where(
        is_fraud == 1,
        rng.choice(["credit", "debit"], size=n_rows, p=[0.65, 0.35]),
        rng.choice(["credit", "debit"], size=n_rows, p=[0.27, 0.73]),
    )

    p_email = np.where(
        is_fraud == 1,
        rng.choice(["gmail.com", "protonmail.com", "yahoo.com", "hotmail.com", None], size=n_rows, p=[0.35, 0.25, 0.15, 0.15, 0.10]),
        rng.choice(["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", None], size=n_rows, p=[0.45, 0.18, 0.12, 0.10, 0.15]),
    )
    r_email = rng.choice(["gmail.com", "anonymous.com", None], size=n_rows, p=[0.18, 0.07, 0.75])

    device_type = np.where(
        products == "C",
        rng.choice(["mobile", "desktop", None], size=n_rows, p=[0.45, 0.45, 0.10]),
        rng.choice(["desktop", "mobile", None], size=n_rows, p=[0.15, 0.12, 0.73]),
    )
    device_info = np.where(
        pd.notna(device_type),
        rng.choice(["Windows", "iOS Device", "MacOS", "SM-G991B", "rv:11.0"], size=n_rows),
        None,
    )

    addr1 = rng.choice([123.0, 204.0, 299.0, 325.0, 441.0, np.nan], size=n_rows, p=[0.2, 0.2, 0.2, 0.18, 0.12, 0.10])
    addr2 = rng.choice([87.0, 60.0, np.nan], size=n_rows, p=[0.84, 0.06, 0.10])

    df_dict: dict[str, Any] = {
        "TransactionID": tx_ids,
        "isFraud": is_fraud,
        "TransactionDT": tx_dt,
        "TransactionAmt": amt,
        "ProductCD": products,
        "card1": card1,
        "card2": card2,
        "card4": card4,
        "card6": card6,
        "addr1": addr1,
        "addr2": addr2,
        "P_emaildomain": p_email,
        "R_emaildomain": r_email,
        "DeviceType": device_type,
        "DeviceInfo": device_info,
    }
    for j in range(1, 13):
        vals = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
        if j in (1, 3, 7):
            vals[is_fraud == 1] += rng.normal(1.8, 0.7, size=int((is_fraud == 1).sum())).astype(np.float32)
        # Inject ~8% realistic missingness into V-features
        mask = rng.random(n_rows) < 0.08
        vals[mask] = np.nan
        df_dict[f"V{j}"] = np.round(vals, 4)

    df = pd.DataFrame(df_dict)
    if len(df) > 100:
        dups = df.sample(n=min(10, max(2, len(df) // 900)), random_state=seed)
        df = pd.concat([df, dups], ignore_index=True)
    return df.reset_index(drop=True)
