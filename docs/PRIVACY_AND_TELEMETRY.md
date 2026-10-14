# OpenKL Telemetry-Free Guarantee & Privacy Policy

This specification fulfills **Phase 82**, formally documenting that OpenKL is 100% telemetry-free and safe for air-gapped enterprise environments.

---

## 🔒 100% Offline & Telemetry-Free Architecture

1. **Zero Phone-Home / Phone-Away Calls**:
   - OpenKL contains **zero tracking pixels, analytics beacons, or remote telemetry endpoints**.
   - No usage statistics, query texts, hardware identifiers, or row counts are ever transmitted over the network.
2. **Air-Gapped & Sovereign Enterprise Ready**:
   - Safe for use in strictly regulated environments (financial trading, defense, healthcare, bioinformatics, and sovereign clouds).
   - Operates completely disconnected from the public internet.
3. **Transparent Fallback Telemetry Distinction**:
   - The phrase `[OpenKL Telemetry]` referenced in `openkl.enable_pandas_compat()` refers **strictly and exclusively** to local console Python `warnings.warn()` notices emitted to the user's terminal/stdout to advise them of fallback performance impacts. No network transmission occurs.
4. **Third-Party Connectors**:
   - Network communication only occurs if explicitly requested by the user through external cloud lakehouse connectors (`s3://`, `gs://`, `az://`) or Arrow Flight remote servers (`flight_connect(...)`).
