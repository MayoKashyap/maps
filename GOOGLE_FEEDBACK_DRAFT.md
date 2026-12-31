# Draft note to Google (not sent)

Form: https://support.google.com/travel/contact/tim (linked from the Contact section of Google's repo)

> The Travel Impact Model falls back to an 83.0% passenger load factor when no carrier data is available.
> I tested whether simple facts (distance, aircraft size, month, direction relative to the carrier's home,
> and home region) can do better for carriers a model has never seen.
>
> On 100 carriers in T-100 (2023 to 2025), each hidden while tested, the average error fell from 9.19 to 8.27
> points. On 30 carriers in Australian BITRE data that never appear in T-100, it fell from 11.92 to 11.37, but
> that gap is within the range of luck. IATA regional averages did no better than 83% in either test.
>
> BITRE publishes passengers and seats by airline, so it may be worth adding as a Tier 1 source
> for any of these carriers that ch-aviation does not already cover.
>
> Code and limits: https://github.com/MayoKashyap/maps
