# Rules for the one-time final test

Written on December 31, 2026, before the model was finished and before anyone
building it had seen how full these airlines were.

**The test:** 32 airlines from Australian government (BITRE) tables that never appear
in the US data, 2023 to early 2026.

1. The model is trained, saved and its fingerprint (SHA-256) recorded first.
2. Same cleaning rules as the US data: at least 4 flights, planes of 30+ seats on average,
   no more passengers than seats, airlines with at least 20,000 seats in total.
3. Rows with no known distance are dropped, for the model and both opponents alike.
4. Score: average miss, with bigger flights counting for more. Same as everywhere else.
5. Opponents: Google's 83%, and IATA's international average for the airline's region that
   year (2025's figure is used for 2026).
6. **Pass** means the average miss is lower than both. The result is written down either way.
7. Also reported, but not used to decide: leaving out Vietnam Airlines, Scoot and Shenzhen
   Airlines (they or their parent company fly to the US), only rows with a well-known distance,
   and how many airlines the model wins on.

**Known limits:** all flights touch Australia; 30 airlines are from Asia Pacific and 2 from
Africa; most distances are approximate. A pass would not prove it works in Europe, the Middle
East or Latin America.
model.joblib SHA-256, recorded before the final test: 6144b7d746b2de8ba69e0838a66853a3a93292d8f8c367575240c89b038848a9
