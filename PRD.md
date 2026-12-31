# Flight fullness predictor PRD

Dec 30, 2026 · @mayur

## The problem and what we are building

Google Flights shows how much pollution each passenger is responsible for. To work that out, Google has to know how full the plane is, because a full plane splits its pollution across more people.

For many flights Google has real numbers. When it has none, it assumes the plane is **83% full**, whichever airline it is. That is written in [Google’s own GitHub repo](https://github.com/google/travel-impact-model), which also says the method for this part may be improved later.

**What we build:** a model that makes a better guess than 83% for an airline it has never seen, and a small website that shows it.

**What a visitor does:** picks a route, a month and a plane size. The page shows three things:

1. Google’s fallback guess: 83%.
2. Our guess, with a range, such as “76%, probably between 65% and 87%” (made-up numbers).
3. How much the pollution per passenger changes because of it.

**Who it is for:** people who work on flight emissions, and anyone curious about the number on Google Flights. For you, it is a project with a clear before and after: Google’s guess against yours.

## Does the problem hold up: first check on real data

Yes, but the improvement is modest. On 93 airlines that fly to the US but not within it, the 83% guess is off by 9.2 points on average. A quick first model got that down to 7.8 to 8.5.

| Method | Average miss, in points | What it is allowed to use |
| --- | --- | --- |
| Google’s 83% | 9.2 | Nothing |
| Straight-line model | 9.0 | Distance, plane size, month, number of flights, domestic or not |
| Tree model, hard test | 8.5 | Same as above |
| Tree model, easier test | 7.8 | Same, plus how full other airlines are on that route |

Every airline was hidden from the model while it was being tested on that airline.

**Airlines really do differ.** On their US flights, Emirates was 76% full and Qatar Airways was 91% full. Across all 123 airlines in the check, about 45% were more than 5 points away from 83%.

**The hard test matters most.** Google uses 83% where public data is missing. In those places we probably won’t know how full other airlines are either. The goal on this test is **8.3 points or lower**, which is 10% better than Google’s 9.2.

**How sure we are:** the tree model’s gain held up when the airlines were randomly re-picked 2,000 times. The straight-line model’s gain did not, so treat that one as a tie with 83%.

**Limits of this check:** it covers January to July 2024 only, and only flights that touch the US. The data is US government T-100 data from a [public copy on GitHub](https://github.com/admacpherson/T-100-Aviation-Data). It includes scheduled passenger flights by airlines with at least 20,000 seats in that period.

## How it fits together: architecture map

There are two parts. Part A learns from past flights and saves what it learned. Part B is the website, which only reads that saved file.

```
PART A: training, run on your laptop
  1. Flight data (T-100 CSV)
       -> 2. Clean-up script (pandas)
       -> 3. Train and test on hidden airlines (scikit-learn)
       -> 4. Saved model file

PART B: website, runs when someone visits
  Visitor <-> 6. Web page (HTML + JavaScript) <-> 5. API (FastAPI)
  The API reads 4. Saved model file
```

The numbers are the order you build them in.

**Words you will see:**

- **CSV:** a plain spreadsheet file.
- **pandas:** a Python tool for working with tables, like Excel in code.
- **scikit-learn:** a Python library with ready-made models.
- **API:** a program that waits for a question over the internet and sends back an answer. The web page asks, the API replies.
- **FastAPI:** a Python tool for writing an API in a few lines.

**Why split it this way:** training is slow and happens rarely, while a visitor wants an answer right away. If the website breaks, your model is safe, and the other way round.

**Why no database, React or AI agent:** the model is one file and the page is one screen. None of those would make the guess any better.

## The math, explained

There are five ideas. Each one starts with the plain version, then the formula.

### 1. How full is a plane?

Divide the people by the seats. The catch comes when you combine flights: add up all the people and all the seats first, then divide.

Say one flight has 10 people in 50 seats (20%) and another has 285 in 300 (95%). Averaging the percentages gives 57.5%. But really 295 of 350 seats were filled, which is 84%. The big plane should count for more, because it has more seats.

```latex
L = \frac{\sum_i p_i}{\sum_i s_i}
```

L is how full, p is the passengers on flight i, and s is its seats. The formal name for L is **load factor**.

### 2. Why fullness changes the pollution number

The plane burns nearly the same fuel either way, so the pollution is a fixed bill split between the passengers. Fewer passengers means a bigger share each.

```latex
e = \frac{E}{s \cdot L} \qquad\Rightarrow\qquad \frac{e_{\text{ours}}}{e_{\text{Google}}} = \frac{0.83}{L_{\text{ours}}}
```

E is the whole flight’s pollution and e is one passenger’s share. When you divide our answer by Google’s, E and s cancel out. That is why we only need the fullness.

If the plane is really 60% full, 0.83 ÷ 0.60 = 1.38, so each person’s share is 38% higher than Google shows. This is simplified: Google also gives some of the pollution to cargo.

### 3. How we score a guess

Take the gap between the guess and the truth, ignore whether it was too high or too low, and average it. Big flights count for more.

```latex
\text{MAE} = \frac{\sum_i s_i \, |L_i - \hat{L}_i|}{\sum_i s_i}
```

The hat on L means “our guess”. The bars mean “drop the minus sign”; without them, a miss of +10 and a miss of −10 would cancel and look perfect. MAE stands for mean absolute error. A score of 8.5 points means we are typically off by 8.5 points.

### 4. How the model learns: gradient boosting

Start with one guess for everyone, the average. Look at where it is wrong. Build a small flowchart of yes/no questions (“longer than 3,000 miles?”, “is it July?”) that predicts those mistakes, and add a small part of its answer to the guess. Then look at the mistakes that are left, and repeat a few hundred times.

```latex
F_m(x) = F_{m-1}(x) + \eta \, h_m(x), \qquad h_m \approx L - F_{m-1}(x)
```

F is the guess after m rounds, x is what we know about the flight, and h is the new small flowchart, called a **tree**. η (eta) is how much of each correction we accept, such as 0.04. Small steps stop one odd flight from throwing the model off.

**Why this and not a straight line?** A straight line says each extra mile always changes fullness by the same amount. Trees can say “distance matters in winter but not in summer”. In the first check, the straight line barely beat 83%.

### 5. How we get a range

To find a low end that the truth falls below only 10% of the time, use a lopsided penalty: guessing too high hurts nine times more than guessing too low. The model learns to guess low. Do the opposite for the high end.

```latex
\rho_q(u) = \begin{cases} q\,u & u \ge 0 \\ (q-1)\,u & u < 0 \end{cases} \qquad u = L - \hat{L}
```

q is 0.1 for the low end and 0.9 for the high end. Between them sits an 80% range.

**Check it:** count how often the truth lands inside. It should be about 80%. The first check got 77%, so the ranges are slightly too narrow.

### The rule that keeps it honest

When you test, hide **whole airlines**, not random rows. If some Emirates rows are in training and others in the test, the model just remembers Emirates. Google’s gap is airlines with no data at all, so the test has to look like that.

## What version 1 must do, and what it leaves out

Version 1 is done when all five of these are true.

| Must do | How you know it works |
| --- | --- |
| Beat 83% on hidden airlines | Average miss of 8.3 points or lower on the hard test |
| Show an honest range | The truth lands inside 78% to 82% of the time |
| Work on airlines outside the US data | Beats 83% on at least 15 airlines whose fullness you look up by hand |
| Answer on a web page | Pick a route, month and plane size, and see all three results within 2 seconds |
| Say where it is weak | The page says it learned from US flights |

**Left out of version 1:**

- Predicting one exact flight on one exact day. The data is monthly.
- Predicting ticket prices or whether you will get an empty seat.
- Accounts, logins and saved searches.
- Rebuilding Google’s full pollution model. We only fix this one number.
- Saying Google used 83% for a specific flight. The page can only say “if Google has no data, it uses 83%”.

## Build plan: where to start

Each step ends with a checkpoint. Tick every box before you start the next step. The numbers in checkpoints 1 to 3 came from running these exact steps on the same file, so yours should match.

Don’t touch the website until checkpoint 4 passes. If the model can’t beat 83%, there is nothing to put on a page.

### Step 1. Get the data and find one number

Download the [T-100 file](https://github.com/admacpherson/T-100-Aviation-Data) (`data/T_T100_SEGMENT_ALL_CARRIER.csv`, 76 MB). In pandas, keep only scheduled passenger flights (`CLASS` is F), then work out how full each airline was.

**Checkpoint 1**

- [x] The raw file has 314,507 rows and 293 airlines.
- [x] After keeping only `CLASS` F, 245,694 rows are left.
- [x] Qatar Airways (`QR`) is 90.9% full and Emirates (`EK`) is 76.2% full.
- [x] All airlines together are 81.9% full.
- [ ] You can explain why 75.3% is the wrong answer for that last one.

**If it’s off:** getting 75.3% means you averaged the percentages. Add up all the passengers and all the seats first, then divide.

**You learn:** loading a table, filtering it, and grouping rows.

### Step 2. Score Google’s guess

Write a function that takes guesses and true values and returns the average miss, with big flights counting more. Run it with 83% for everything.

**Checkpoint 2**

- [x] By hand: guess 83% for a 100-seat flight that was 73% full and a 300-seat flight that was 87% full. Your function returns 5.5 points.
- [x] The cleaned table has 102,002 rows and 123 airlines.
- [x] 93 of those airlines never fly within the US. They have 11,321 rows.
- [x] Google’s 83% misses by 9.2 points on those 93 airlines, and by 7.8 on all 123.

**If it’s off:** if the row count is wrong, a cleaning rule is missing. If only the score is wrong, check that bigger flights count for more.

**To match those numbers, clean in this order:**

1. Keep only passenger planes (`AIRCRAFT_CONFIG` is 1). Drop rows with no seats, no flights, or more passengers than seats.
2. Add up what’s left into one row per airline, route and month.
3. Drop rows with fewer than 4 flights, or planes under 30 seats on average.
4. Drop airlines with fewer than 20,000 seats in total.

**You learn:** how to measure whether a guess is any good, before you have a model.

### Step 3. Train the first model

Use only distance, plane size, month, and domestic or not. The first check also used the number of flights, but a visitor won’t know that, and leaving it out barely changes the score.

Split the data into 10 parts with `GroupKFold`, grouped by airline, so each airline is always tested by a model that never saw it. Try the straight line first, then the tree model (`HistGradientBoostingRegressor`, with its default settings). Tell both that rows with more seats count for more (`sample_weight`).

**Checkpoint 3**

Score everything on the 93 airlines from checkpoint 2.

- [x] No airline is ever in both the training part and the test part. Have the code check this and print the result.
- [x] The straight line misses by about 8.9 points.
- [x] The tree model misses by about 8.7 points. Anything from 8.5 to 8.9 is fine.
- [x] The tree model beats 83% on more than half of the 93 airlines. It should be around 60 to 70. *(58 when airlines are grouped by name, 61 when grouped by code; 58 to 62 across shuffles.)*
- [ ] Now cheat on purpose: split the rows at random instead. The score improves to about 7.9. You can explain why that number is fake.

**If it’s off:** a score below 8.3 this early is a warning, not good news. The model is probably seeing the airline it is being tested on, or the answer itself (passengers) is one of its inputs.

**You learn:** training, testing, and why hiding whole airlines matters.

### Step 4. Make it better, and prove it outside the US

This is the real work, and the part that makes the project yours.

- **Add facts you could know about any airline:** whether it is a budget airline, its home region, and whether the route is a holiday route.
- **Add more months.** The government site has data up to September 2026. Seven months is not enough to learn the seasons.
- **Add a tougher opponent:** the average for the airline’s region. The airline trade group IATA [publishes these](https://www.iata.org/en/pressroom/2026-releases/2026-01-08-02/). African airlines averaged 74.3% in November 2025, so a regional average might beat 83% with no model at all. Yours has to beat both.
- **Test outside the US.** Australia’s government [publishes monthly tables](https://www.bitre.gov.au/publications/ongoing/international_airline_activity-monthly_publications) of how full each international airline was. Use the airlines that aren’t in the US data as the final test, and look at them only once.

**Checkpoint 4a: better on the US data**

- [x] The data covers at least 24 months, and every month of the year appears at least twice.
- [x] You re-scored Google’s 83% on the new data. Checkpoint 2’s 9.2 no longer applies once the data changes.
- [x] You added new facts one at a time and wrote down the score after each. Facts that didn’t help are gone.
- [ ] The model’s average miss is at least 10% lower than Google’s. On the original file that means 8.3 or lower. *(Not proven: 10.0% over 3 shuffles, 9.7% over 10. Go or stop allows moving on.)*
- [x] The model also beats the regional average.
- [x] The truth lands inside your range 78% to 82% of the time.

**Checkpoint 4b: works outside the US**

- [x] You have a list of at least 15 airlines that never appear in the US data, with how full each really was and a link for each number.
- [x] The model was finished and saved before you scored it on them.
- [x] The average miss on them is lower than Google’s 83% and lower than the regional average.
- [x] You wrote the result down, even if you lost.

**Go or stop:** beating both 83% and the regional average in 4a and 4b is the minimum for going on to step 5. The 10% is the goal. If you beat both but miss 10%, go on and report the real number.

### Step 5. Save the model and build the API

Save the model to a file. Write one FastAPI address, `/predict`, that takes the two airports, the month and the plane size. It looks up the distance and whether the flight is domestic. Then it returns the guess, the range and the change in pollution.

**Checkpoint 5**

- [x] The test page FastAPI makes for you (`/docs`) opens, and typing in a flight gives numbers back.
- [x] Everything the model needs is either asked for or looked up. If step 4 added “budget airline or not”, the API asks for it.
- [x] For 5 flights, the API gives the same guess as running the model directly.
- [x] The pollution math is right: a guess of 60% gives +38%, 83% gives 0%, and 91% gives −9%.
- [x] Month 13, a made-up airport and a plane with 0 seats each give a clear error, not a guess.
- [x] It answers in under 1 second.

### Step 6. Build the page and put it online

One HTML file with three inputs and a result. Its JavaScript sends the choices to `/predict` and shows the reply. Then host it and write a README that opens with the before and after numbers.

**Checkpoint 6**

- [x] The page shows all three results: Google’s 83%, your guess with its range, and the change in pollution.
- [x] Results appear within 2 seconds of pressing the button.
- [ ] It works on a phone, at a public link, with your laptop closed.
- [x] The page says it learned from US flights, and that 83% is only what Google uses when it has no data.
- [x] A wrong airport shows a message a normal person understands.
- [ ] A friend gets a result without you explaining anything, and can tell you what it means.

### Step 7. Send it to Google

Google takes suggestions for this model through a feedback form linked in its repo, not through code. Send a short note with your numbers and a link.

**Checkpoint 7**

- [ ] You re-read Google’s repo that day, and the 83% is still there.
- [ ] The README opens with Google’s average miss, yours, and how many airlines you tested.
- [ ] Someone else can follow the README and get the same numbers.
- [ ] The README says what doesn’t work.
- [ ] You sent the feedback form and saved a copy of what you wrote.

### Folder layout

```
flight-fullness/
  data/          the raw files, never edited
  clean.py       step 1
  score.py       step 2
  train.py       steps 3 and 4, saves model.joblib
  api.py         step 5
  index.html     step 6
  README.md
```

## Risks, competitors and links to learn from

The biggest risk is that the model only works on flights that touch the US. That is why the test outside the US comes before the website.

| Risk | What to do |
| --- | --- |
| It works on US flights but not elsewhere | Run the Australia test in step 4. If you lose to 83% there, say so and present it as a study of when 83% fails |
| A simple regional average does just as well | Then that is your finding, and a simple fix Google could use. Report it |
| The gain stays small | Report the average miss for each airline, not just one total. The biggest misses are where a better guess helps most |
| Google changes its method first | The repo was last updated on December 9, 2026. Check it before you start and before you publish |

**When to stop:** if after step 4 you can’t beat both 83% and the regional average, don’t build the website.

### Who else does something close

| Who | What they do | How this is different |
| --- | --- | --- |
| [Google](https://github.com/google/travel-impact-model) | Uses real averages when it has them, 83% when it doesn’t | We only work on the 83% case |
| [RouteLoads](https://routeloads.com/) | Shows past averages for US routes | It looks up history and doesn’t predict for unseen airlines |
| [StaffTraveler](https://stafftraveler.com/) | Tells airline staff which flights have empty seats | It is about getting a seat, not pollution |
| [Research using ticket prices](https://www.sesarju.eu/sites/default/files/documents/sid/2025/papers/SIDs_2025_paper_35-final.pdf) | Guesses how full single flights are from fares | It needs fare data, which isn’t free |

No one turned up who is fixing Google’s 83% fallback. That comes from a handful of searches, so check again before you call it the first.

### What to watch, in the order you need it

| Step | Link | What you get from it |
| --- | --- | --- |
| 1 | [Grouping and aggregating in pandas](https://www.youtube.com/watch?v=txMdrV1Ut64) | How to add up passengers and seats for each airline |
| 3 | [Cross validation, StatQuest](https://www.youtube.com/watch?v=fSytzGwwBVw) | Why you test on data the model hasn’t seen |
| 3 | [Bias and variance, StatQuest](https://www.youtube.com/watch?v=EuBBz3bI-aA) | Why a model can look great in training and fail in testing |
| 3 | [Gradient boosting, part 1, StatQuest](https://www.youtube.com/watch?v=3CC4N4z3GJc) | Idea 4 in the math section, drawn out slowly |
| 4 | [Prediction ranges, scikit-learn guide](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html) | Working code for the low and high ends (to read, not a video) |
| 5 | [FastAPI course for beginners](https://www.youtube.com/watch?v=tLKKmouUams) | How to build the `/predict` address |
| 6 | [Fetch API for beginners](https://www.youtube.com/watch?v=cN2TMpliiao) | How the page asks the API for an answer |

These were picked from their titles and descriptions, not watched all the way through.
