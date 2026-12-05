# Dynamic graph: seal wear scenario

Seal wear starts **2026-11-13 12:00:00** (bearing temperature becomes a real cause of trips).

| | Result |
|---|---|
| Drift alarm (twin stops explaining trips) | 2026-11-14 23:59:00 (+36 h)
| Change point estimated | 2026-11-14 10:59:00 (+23 h vs truth) |
| New trip cause confirmed | bearing_temp at 2026-11-16 23:59:00 (+84 h)
| False alarm before wear | no |

| | Old twin (healthy period) | Updated twin (after change) | Real plant |
|---|---|---|---|
| Trip causes | pressure | bearing_temp, pressure | pressure, vibration, bearing_temp |
| Risk now | 15% | 40% | 35% |
| Risk with coolant 90 L/min | 15% | 19% | 20% |
| Old twin's fix | valve 55 → 55.3 | | true risk after: 34% |
| Updated twin's fix | valve 55 → 72.2 | | true risk after: 15% |
