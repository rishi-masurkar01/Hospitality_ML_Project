Hospitality ML Project — Week 4: Data Visualization & Storytelling
"A Tuesday at the Front Desk"
Author: Krishna M
Date: December 2026

OVERVIEW
--------
This self-contained package transforms 118,563 cleaned real overnight hotel bookings
from the peer-reviewed Hotel Booking Demand Dataset (Antonio, de Almeida, & Nunes,
2019, Data in Brief, 22, 41-49; merged TidyTuesday CSV, 119,390 x 32) into a
plain-English visual narrative designed for non-technical managers and analysts.

Using Python (Matplotlib, Seaborn, and offline Plotly), the report follows four
mutually exclusive hierarchical guest profiles (assigned in priority order:
1) High-Value Families -> 2) Short-Notice Weekday Stays -> 3) Thoughtful Planners
-> 4) Long-Lead, No-Request Bookings (90+ Days) -> 5) Other Everyday Stays) across six 300-DPI visual scenes
and a 100% offline interactive Plotly explorer (covering selected views from Scenes 1-3).

KEY VERIFIED STORY FINDINGS (n = 118,563)
-----------------------------------------
- Raw CSV SHA-256: 7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06
- Data Cleaning & Scope: 119,390 raw -> 118,563 cleaned overnight stays (99.31%
  retained; removed 180 zero-guest, 645 remaining zero-night stays as an overnight
  scope exclusion [retaining them gives 37.08% vs. 37.26% cancel/no-show rate], and
  2 invalid ADR rows; 1,165 zero-ADR stays retained; blank agent/company IDs are not
  recorded / not applicable).
- Overall Cancellation / No-Show Rate (`is_canceled`): 37.26% combined
  (36.25% Canceled [42,982] + 1.01% No-Show [1,193]; 74,388 Check-Outs).
- Scene 1 (Hierarchical Front Desk Profiles):
    * Short-Notice Weekday Stays:         n=10,911 ( 9.2%) | EUR 132/stay |  9.2% cancel/no-show | 14.0% repeat
    * Thoughtful Planners (2+ Requests):  n=12,133 (10.2%) | EUR 459 est. stay value | 23.0% cancel/no-show | 16.3% Check-Out share
    * High-Value Families (With Kids):    n= 9,293 ( 7.8%) | EUR 623/stay | 35.1% cancel/no-show | EUR 155/night
    * Long-Lead, No-Request (90+ Days):   n=31,095 (26.2%) | EUR 339 est. stay value | 63.9% cancel/no-show (42.9% No Deposit, n=19,420; 42.8% excl. NR)
- Scene 2 (Seasonal Rhythm, Year-Normalized):
    * Lisbon City Hotel peaks in May (4,092/mo; EUR 122/nt vs. EUR 83/nt in Jan).
    * Algarve Beach Resort nightly price nearly quadruples in August (EUR 188/nt vs. EUR 50/nt in Jan).
- Scene 3 (Lead-Time Cliff):
    * Same-week (0-7d): 9.7% cancel/no-show (9.3% excl. Non Refund) vs. 6+ months: 57.1% (38.4% excl. Non Refund).
- Scene 4 (Risk Map): Direct same-week = 8% vs. Groups 6+ months = 72%
  (Corporate 181+ days has n=47; 948 Complementary/Aviation/Undefined rows sit outside the 5 main channels).
- Scene 5 (Special Requests Association): 0 requests = 48.0% cancel/no-show (EUR 321/stay)
  -> 1 request = 22.1% (EUR 396) -> 3+ requests = 16.9% (EUR 512).
- Scene 6 (Deposit Detective Check): Out of 14,586 Non Refund bookings, 14,459 (99.13%) are
  Canceled and 34 (0.23%) are No-Show (99.36% combined; 93 Check-Outs). Under an illustrative
  upper-bound assumption that full booking value was collected on all Non Refund bookings (not
  verified revenue), Long-Lead, No-Request share shifts from 16.5% (Check-Out Bookings Only) to 24.1%.

PACKAGE CONTENTS
----------------
- Hospitality_Week4_Visual_Storytelling_KrishnaM.docx  (Word storytelling report with native Headings & TOC)
- week4_visual_storytelling.py                         (modular script generating 6 charts, offline Plotly HTML & JSON)
- week4_visual_storytelling_notebook.ipynb             (executed verification & presentation notebook)
- interactive_hospitality_story.html                   (100% offline Plotly explorer covering Scenes 1-3)
- data/hotel_booking_demand.csv                        (verified public PMS dataset)
- data/week4_storytelling_summary.json                 (exact JSON record of all story metrics)
- data/charts/01_*.png .. 06_*.png                     (six 300-DPI storytelling figures)
- .python-version, requirements.txt, README.txt

REPRODUCING FROM SCRATCH
------------------------
    pip install -r requirements.txt
    python3 week4_visual_storytelling.py

OPTIONAL: RUNNING THE JUPYTER NOTEBOOK
--------------------------------------
    pip install jupyter
    jupyter nbconvert --to notebook --execute --inplace week4_visual_storytelling_notebook.ipynb
