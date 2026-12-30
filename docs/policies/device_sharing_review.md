# Shared Device & IP Link Analysis SOP (Simulation Only)

## Scope
Applies when entity network analysis highlights a device, IP address, or merchant cluster linked to two or more customer accounts.

## Key Governance Rule
- Connected accounts MUST NOT be automatically labeled as fraudulent solely because they share a device or IP address.
- Legitimate causes include household devices, corporate VPNs, carrier NAT gateways, and shared Wi-Fi networks.

## Investigation Checklist
1. Confirm the count of distinct customers sharing the device or IP and how many have prior flagged transactions.
2. Inspect timestamps for simultaneous logins or rapid cross-account retry sequences.
3. Check whether linked transactions involve repeated high-risk merchant categories (`crypto_gateway`, `wire_transfer`, `digital_goods`).
4. Escalate clusters with multiple flagged accounts and synchronized bursts for manual review.
